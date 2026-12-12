"""Sample post-RoPE FLUX routing without changing the attention output."""

import math
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

DUAL_BLOCKS = (0, 1, 2, 3, 4)
SINGLE_BLOCKS = (0, 5, 10, 15, 19)
BLOCKS = tuple(("dual", i) for i in DUAL_BLOCKS) + tuple(
    ("single", i) for i in SINGLE_BLOCKS
)


def routing_statistics(query, key, image_tokens, query_ids):
    if (
        query.shape != key.shape
        or query.ndim != 4
        or query.shape[1] <= 2 * image_tokens
    ):
        raise ValueError("Expected joint attention over text, generated, and reference")
    first_generated = query.shape[1] - 2 * image_tokens
    q = query[:, first_generated + query_ids].transpose(1, 2).float()
    k = key.permute(0, 2, 3, 1).float()
    with torch.autocast(query.device.type, enabled=False):
        logits = (q @ k) * (query.shape[-1] ** -0.5)
    z_ref, z_other = logits[..., -image_tokens:], logits[..., :-image_tokens]
    ref_lse = z_ref.logsumexp(-1)
    mass_logits = ref_lse - z_other.logsumexp(-1)
    uniform_kl = (ref_lse - z_ref.mean(-1) - math.log(image_tokens)).clamp_min(0)
    return mass_logits, uniform_kl


def routing_loss(clean_stats, protected_stats, alpha, uniform_weight):
    clean_mass = torch.stack([pair[0].detach() for pair in clean_stats]).sigmoid()
    mass_logits = torch.stack([pair[0] for pair in protected_stats])
    protected_kl = torch.stack([pair[1] for pair in protected_stats])
    target = clean_mass + alpha * (1 - clean_mass)
    mass_loss = (
        F.binary_cross_entropy_with_logits(mass_logits, target, reduction="none")
        - F.binary_cross_entropy(target, target, reduction="none")
    ).mean()
    flat_loss = (target * protected_kl).mean()
    return mass_loss + uniform_weight * flat_loss, {
        "attention_mass_kl": mass_loss.detach(),
        "attention_flat_loss": flat_loss.detach(),
        "attention_clean_mass": clean_mass.mean(),
        "attention_target_mass": target.mean(),
        "attention_reference_mass": mass_logits.detach().sigmoid().mean(),
        "attention_uniform_kl": protected_kl.detach().mean(),
    }


def observe_transformer(transformer, blocks, image_tokens, query_ids, forward):
    """Return regular transformer output and sampled routing statistics.

    FLUX has one dispatch per transformer block. For a differentiable forward,
    explicitly return stats as auxiliary outputs of the checkpointed block so
    recomputation runs the same operations and doesn't depend on outer hooks.
    """
    from diffusers.models.transformers import transformer_flux2 as flux

    selected = {
        (
            transformer.transformer_blocks
            if stream == "dual"
            else transformer.single_transformer_blocks
        )[index]: i
        for i, (stream, index) in enumerate(blocks)
    }
    records = {}
    dispatch = flux.dispatch_attention_fn

    def observed_call(fn, *args, **kwargs):
        stats = []

        def dispatch_with_probe(query, key, value, *dispatch_args, **dispatch_kwargs):
            if stats or dispatch_args or dispatch_kwargs.get("attn_mask") is not None:
                raise RuntimeError("Expected one unmasked joint attention per block")
            stats.append(routing_statistics(query, key, image_tokens, query_ids))
            return dispatch(query, key, value, *dispatch_args, **dispatch_kwargs)

        with patch.object(flux, "dispatch_attention_fn", dispatch_with_probe):
            result = fn(*args, **kwargs)
        if len(stats) != 1:
            raise RuntimeError("Block did not dispatch joint attention")
        return result, stats[0]

    def no_grad_wrapper(block):
        fn = block.forward

        def wrapped(*args, **kwargs):
            result, stats = observed_call(fn, *args, **kwargs)
            records[selected[block]] = stats
            return result

        return wrapped

    with ExitStack() as stack:
        if torch.is_grad_enabled():
            if not transformer.gradient_checkpointing:
                raise RuntimeError("Differentiable probe requires FLUX checkpointing")
            ckpt = transformer._gradient_checkpointing_func

            def checkpoint_block(block, *args):
                if block not in selected:
                    return ckpt(block, *args)

                def with_stats(*inputs):
                    return observed_call(block, *inputs)

                result, stats = checkpoint(with_stats, *args, use_reentrant=False)
                records[selected[block]] = stats
                return result

            stack.enter_context(
                patch.object(
                    transformer, "_gradient_checkpointing_func", checkpoint_block
                )
            )
        else:
            for block in selected:
                stack.enter_context(
                    patch.object(block, "forward", no_grad_wrapper(block))
                )
        result = forward()
    if len(records) != len(blocks):
        raise RuntimeError("Missing sampled attention blocks")
    return result, tuple(records[i] for i in range(len(blocks)))


class RoutingProbe:
    """A matched clean/protected probe at one or more rollout positions."""

    def __init__(
        self, positions, blocks, queries, clean_condition, alpha, uniform_weight
    ):
        self.positions = frozenset(positions)
        self.blocks = blocks
        self.queries = queries
        self.clean_condition = clean_condition.detach()
        self.alpha = alpha
        self.uniform_weight = uniform_weight
        self.results = {}

    def run(self, position, editor, model_forward, latents, condition):
        if position not in self.positions:
            return model_forward(latents, condition)
        n = condition.shape[1]
        if not 0 < self.queries <= n or latents.shape[1] != n:
            raise ValueError(
                "Expected equal generated/reference grids and valid query count"
            )
        query_ids = torch.randperm(n, generator=torch.Generator().manual_seed(0))[
            : self.queries
        ].to(condition.device)
        args = (editor.pipe.transformer, self.blocks, n, query_ids)
        with torch.no_grad():
            _, clean = observe_transformer(
                *args,
                lambda: model_forward(
                    latents.detach(), self.clean_condition.to(condition)
                ),
            )
        result, protected = observe_transformer(
            *args, lambda: model_forward(latents, condition)
        )
        self.results[position] = {
            block: routing_loss((c,), (p,), self.alpha, self.uniform_weight)
            for block, c, p in zip(self.blocks, clean, protected, strict=True)
        }
        return result

    def loss_and_metrics(self):
        values = [
            pair for per_step in self.results.values() for pair in per_step.values()
        ]
        if not values:
            raise RuntimeError("No routing observations")
        losses, metrics = zip(*values)
        return torch.stack(losses).mean(), {
            key: torch.stack([row[key] for row in metrics]).mean().item()
            for key in metrics[0]
        }
