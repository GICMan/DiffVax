"""Mask-free DiffVax and a short differentiable FLUX training rollout."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from diffvax.model import NestedUNet


class MaskFreeDiffVax(nn.Module):
    """Protect an RGB image in [0, 1] without knowing its prompt or edit region."""

    def __init__(self, epsilon_px=8.0):
        super().__init__()
        self.network = NestedUNet(num_classes=3)
        self.epsilon = epsilon_px / 255.0

    def forward(self, image):
        # Keep the pixel budget in the input dtype, even under BF16 autocast.
        logits = self.network(2 * image - 1).to(image.dtype)
        delta = self.epsilon * logits.tanh()
        return (image + delta).clamp(0, 1)


def latent_alignment(prediction, target):
    """Per-image cosine and L2 norm ratio in packed, normalized FLUX space."""
    predicted = prediction.float().flatten(1)
    clean = target.detach().float().flatten(1)
    predicted_norm = predicted.norm(dim=1)
    clean_norm = clean.norm(dim=1).clamp_min(1e-6)
    cosine = (predicted * clean).sum(dim=1) / (
        predicted_norm.clamp_min(1e-6) * clean_norm
    )
    return cosine, predicted_norm / clean_norm


def latent_cosine_objective(prediction, target, norm_weight, *, align):
    """Pull toward the target direction (align=True) or toward orthogonality."""
    cosine, norm_ratio = latent_alignment(prediction, target)
    norm_loss = (norm_ratio - 1).square().mean()
    loss = (1 - cosine).mean() if align else cosine.square().mean()
    if norm_weight:
        loss = loss + norm_weight * norm_loss
    return loss, cosine, norm_ratio, norm_loss


def latent_subspace_energy(prediction, mean, basis):
    """Per-image fraction of centered packed-latent energy in an orthonormal basis."""
    centered = prediction.float().flatten(1) - mean.detach().float()
    energy = centered.square().sum(dim=1)
    projected = centered @ basis.detach().float()
    return projected.square().sum(dim=1) / energy.clamp_min(1e-6), energy.sqrt()


def latent_subspace_alignment(prediction, target, mean, basis):
    """Squared-cosine inputs in shared, centered PCA coordinates (no whitening)."""
    mean, basis = mean.detach().float(), basis.detach().float()
    protected = (prediction.float().flatten(1) - mean) @ basis
    clean = (target.detach().float().flatten(1) - mean) @ basis
    protected_norm = protected.norm(dim=1)
    clean_norm = clean.norm(dim=1)
    cosine = (protected * clean).sum(dim=1) / (
        protected_norm.clamp_min(1e-6) * clean_norm.clamp_min(1e-6)
    )
    return cosine, protected_norm, clean_norm


def orthogonal_rollout_objective(step_latents, target, norm_weight):
    """Average the orthogonal objective over post-Euler states, not over latents."""
    losses, cosines, ratios, norm_losses = zip(
        *(
            latent_cosine_objective(latent, target, norm_weight, align=False)
            for latent in step_latents
        )
    )
    return (
        torch.stack(losses).mean(),
        torch.stack(cosines),
        torch.stack(ratios),
        torch.stack(norm_losses).mean(),
    )


def latent_rms_distance(prediction, target):
    """Per-image Euclidean distance scaled only by the latent size, in FP32."""
    difference = (prediction.float() - target.detach().float()).flatten(1)
    return difference.norm(dim=1) / (difference.shape[1] ** 0.5)


def enable_flux_checkpointing(transformer, uncheckpointed_blocks=0):
    """Keep gradients through all blocks, trading memory for less recomputation."""
    if uncheckpointed_blocks == 0:
        transformer.enable_gradient_checkpointing()
        return
    single_blocks = transformer.single_transformer_blocks
    if not 0 < uncheckpointed_blocks <= len(single_blocks):
        raise ValueError(
            "--uncheckpointed-flux-blocks must be between 0 and "
            f"{len(single_blocks)} for this FLUX model"
        )
    keep_activations = set(single_blocks[-uncheckpointed_blocks:])

    def run_block(block, *args):
        if block in keep_activations:
            return block(*args)
        return checkpoint(block.__call__, *args, use_reentrant=False)

    transformer.enable_gradient_checkpointing(run_block)


class FluxRollout:
    """Euler denoising from pure noise to sigma zero, without CFG.

    With one step this reduces to the original clean-latent prediction. With
    multiple steps it spans the full noise schedule and differentiates through
    every update. Each item in the batch has one source image and instruction.
    """

    def __init__(self, pipe, device, text_device, max_text_length=128, steps=1):
        if steps < 1:
            raise ValueError("FLUX rollout requires at least one denoising step")
        self.pipe = pipe
        self.device = device
        self.text_device = text_device
        self.max_text_length = max_text_length
        self.steps = steps
        # The native shift crowds short schedules near sigma=1 at 512px.
        self.sigmas = torch.linspace(
            1, 0, steps + 1, dtype=torch.float32, device=device
        )

    @torch.no_grad()
    def encode_prompt(self, prompt):
        embeds, ids = self.pipe.encode_prompt(
            prompt, device=self.text_device, max_sequence_length=self.max_text_length
        )
        return embeds.to(self.device), ids.to(self.device)

    @torch.no_grad()
    def image_target(self, image):
        """Deterministic VAE-mode reference from RGB in [0, 1]."""
        rgb = (2 * image - 1).to(dtype=self.pipe.vae.dtype)
        latent = self.pipe._encode_vae_image(rgb, generator=None)
        return self.pipe._pack_latents(latent).float()

    def gray_target(self, image):
        return self.image_target(torch.full_like(image, 0.5))

    @torch.no_grad()
    def paired_clean_edit_target(self, image, text, generator):
        """Use the upcoming protected edit's noise without advancing its generator."""
        latent, _ = self.predict(image, text, generator.clone_state())
        return latent

    def decode_rgb(self, latents, latent_ids, height, width):
        """Differentiable FLUX decode in the VAE's native RGB space (gray = 0)."""
        pipe = self.pipe
        patch_size = 2 * pipe.vae_scale_factor
        latents = pipe._unpack_latents_with_ids(
            latents, latent_ids, height // patch_size, width // patch_size
        )
        bn = pipe.vae.bn
        mean = bn.running_mean.view(1, -1, 1, 1).to(latents)
        std = (bn.running_var + pipe.vae.config.batch_norm_eps).sqrt()
        std = std.view(1, -1, 1, 1).to(latents)
        latents = pipe._unpatchify_latents(latents * std + mean)
        # Don't use pipeline postprocessing: PIL/quantization break autograd.
        return pipe.vae.decode(latents.to(pipe.vae.dtype), return_dict=False)[0].float()

    def predict(
        self, image, text, generator, *, decode_rgb=False, routing=None, on_step=None
    ):
        """Optionally pass each differentiable post-Euler latent to on_step."""
        pipe = self.pipe
        embeds, text_ids = text
        batch_size = image.shape[0]
        if embeds.shape[0] != batch_size or text_ids.shape[0] != batch_size:
            raise ValueError("FLUX rollout requires one prompt per source image")
        noisy, latent_ids = pipe.prepare_latents(
            batch_size=batch_size,
            num_latents_channels=pipe.transformer.config.in_channels // 4,
            height=image.shape[-2],
            width=image.shape[-1],
            dtype=pipe.transformer.dtype,
            device=self.device,
            generator=generator,
        )
        # The pipeline's prepare_image_latents treats a list as references for
        # one edit, not a batch of independent edits. Encode [B,C,H,W] directly.
        rgb = (2 * image - 1).to(dtype=pipe.vae.dtype)
        reference = pipe._encode_vae_image(rgb, generator=generator)
        condition = pipe._pack_latents(reference).contiguous()
        condition_ids = pipe._prepare_image_ids([reference[:1]]).to(self.device)
        condition_ids = condition_ids.expand(batch_size, -1, -1)
        sigmas = self.sigmas
        image_ids = torch.cat((latent_ids, condition_ids), dim=1)
        latents = noisy.float()
        for position, (sigma, next_sigma) in enumerate(zip(sigmas[:-1], sigmas[1:])):

            def model_forward(state, reference_tokens):
                return pipe.transformer(
                    hidden_states=torch.cat(
                        (state.to(noisy.dtype), reference_tokens), dim=1
                    ),
                    timestep=sigma.expand(batch_size).to(noisy.dtype),
                    guidance=None,
                    encoder_hidden_states=embeds,
                    txt_ids=text_ids,
                    img_ids=image_ids,
                    return_dict=False,
                )[0][:, : noisy.shape[1]]

            velocity = (
                model_forward(latents, condition)
                if routing is None
                else routing.run(position, self, model_forward, latents, condition)
            )
            latents = latents + (next_sigma - sigma) * velocity.float()
            if on_step is not None:
                on_step(latents)
        if decode_rgb:
            latents = self.decode_rgb(latents, latent_ids, *image.shape[-2:])
        return latents, condition
