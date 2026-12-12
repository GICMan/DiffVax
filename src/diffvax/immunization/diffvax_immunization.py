"""DiffVax immunization against diffusion attacks."""

import math
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from diffvax.model import NestedUNet
from diffvax.utils import set_seed_lib


class ImmunizationDataset(torch.utils.data.Dataset):
    """Dataset for immunization training."""

    def __init__(self, img_list, img_mask_list, prompt_list):
        self.img_list = img_list
        self.img_mask_list = img_mask_list
        self.prompt_list = prompt_list

    def __getitem__(self, index):
        img = self.img_list[index]
        img_mask = self.img_mask_list[index]
        prompt = self.prompt_list[index]
        return img, img_mask, prompt

    def __len__(self):
        return len(self.img_list)


class DiffVaxImmunization:
    def __init__(
        self,
        attack_model,
        config,
        load_existing=False,
        existing_iter_num=0,
        load_path=None,
        output_dir=None,
    ):
        self.model_name = "DiffVaxImmunization"
        self.attack_model = attack_model
        self.step_size = 1
        self.eps = 32 / 255
        self.clamp_min = -1
        self.clamp_max = 1
        self.output_dir = output_dir or "outputs"

        unetmodel = NestedUNet(num_classes=3)
        self.unetmodel = unetmodel.to("cuda")
        learning_rate = config["learning_rate"]
        self.optimizer = torch.optim.Adam(unetmodel.parameters(), lr=learning_rate)

        self.load_existing = load_existing
        self.existing_iter_num = existing_iter_num

        if self.load_existing:
            self.unetmodel.load_state_dict(torch.load(load_path, weights_only=True))
        self.model = self.unetmodel

        for param in self.unetmodel.parameters():
            param.requires_grad = True

        generator = torch.Generator(device="cuda")
        self.generator = generator

    def immunize_img(self, img, img_mask, epsilon=32):
        """Apply immunization perturbation to image."""
        img_f = img.float().cuda()
        unet_out = self.unetmodel.forward(img_f)
        unet_out = unet_out.half().cuda() * (1 - img_mask)

        img_adv = torch.clamp(img + unet_out, self.clamp_min, self.clamp_max)

        return img_adv, unet_out

    def _checkpoint_prefix(self, iter_num, alpha, loss_type, batch_size):
        models_dir = os.path.join(self.output_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        existing_folders = [
            d for d in os.listdir(models_dir)
            if os.path.isdir(os.path.join(models_dir, d)) and d.isdigit()
        ]
        last_idx = max([int(x) for x in existing_folders], default=0) + 1
        run_dir = os.path.join(models_dir, str(last_idx))
        os.makedirs(run_dir, exist_ok=True)

        if self.load_existing:
            path_of_models = os.path.join(
                models_dir,
                "sd15_all_images_half_mult_img_mult_prompt_immunization_model_"
                f"{self.model_name}_iter_{iter_num + self.existing_iter_num}"
                f"_alpha_{alpha}_loss_{loss_type}",
            )
        else:
            path_of_models = os.path.join(
                run_dir,
                f"sd15_all_images_{self.model_name}_iter_{iter_num}_alpha_{alpha}_loss_{loss_type}_batch_{batch_size}",
            )

        return path_of_models

    def train_immunization_all_images_batch(
        self,
        img_list=None,
        img_mask_list=None,
        prompt_list=None,
        target_image=None,
        iter_num=2000,
        SEED=5,
        batch_size=2,
        alpha=1,
        loss_type="l2",
        wandb_run=None,
        *,
        dataset=None,
    ):
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if distributed else 0
        world_size = dist.get_world_size() if distributed else 1
        set_seed_lib(SEED + rank)
        global_step = 0

        cpu_dataset = dataset is not None
        if dataset is None:
            dataset = ImmunizationDataset(img_list, img_mask_list, prompt_list)
        if not len(dataset) or iter_num < 1 or batch_size < 1:
            raise ValueError("Training requires data, positive epochs and batch size")

        device = next(self.unetmodel.parameters()).device
        sampler = DistributedSampler(dataset, seed=SEED) if distributed else None
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            pin_memory=device.type == "cuda" and cpu_dataset,
        )
        model = self.unetmodel.train()
        if distributed:
            model = DistributedDataParallel(model, device_ids=[device.index])
        scaler = torch.cuda.amp.GradScaler()

        checkpoint_prefix = None
        if rank == 0:
            checkpoint_prefix = self._checkpoint_prefix(
                iter_num, alpha, loss_type, batch_size
            )

        def save_checkpoint(suffix):
            if checkpoint_prefix is not None:
                path = checkpoint_prefix + suffix
                torch.save(self.unetmodel.state_dict(), path)
                return path
            return None

        for epoch_i in range(iter_num):
            if sampler is not None:
                sampler.set_epoch(epoch_i)
            with tqdm(dataloader, disable=rank != 0) as pbar:
                for img_batch, mask_batch, prompt_batch in pbar:
                    img_batch = img_batch.to(device, non_blocking=True)
                    mask_batch = mask_batch.to(device, non_blocking=True)
                    self.optimizer.zero_grad()

                    unet_out = model(img_batch.float())
                    unmasked = 1 - mask_batch
                    img_adv = torch.clamp(
                        img_batch + unet_out.half() * unmasked,
                        self.clamp_min,
                        self.clamp_max,
                    )
                    img_out = self.attack_model.attack(
                        prompt=prompt_batch,
                        masked_image=img_adv,
                        mask=mask_batch,
                        num_inference_steps=4,
                        batch_size=img_batch.size(0),
                    )

                    # Count pixels globally in FP32; a 512x512 mask can overflow FP16.
                    edit_sum = (img_out * mask_batch).abs().sum(dtype=torch.float32)
                    perturbation = (img_adv - img_batch) * unmasked
                    perturb_sum = alpha * perturbation.abs().sum(dtype=torch.float32)
                    totals = torch.stack(
                        (
                            edit_sum,
                            perturb_sum,
                            mask_batch.sum(dtype=torch.float32),
                            unmasked.sum(dtype=torch.float32),
                        )
                    ).detach()
                    if distributed:
                        dist.all_reduce(totals)
                    mask_count, unmasked_count = totals[2:].unbind()
                    edit_loss, perturbation_loss = (totals[:2] / totals[2:]).tolist()
                    loss_value = edit_loss + perturbation_loss
                    # All ranks must make the same decision before DDP backward.
                    if not math.isfinite(loss_value):
                        step = global_step + 1
                        if rank == 0:
                            tqdm.write(f"Stopping at step {step}: non-finite loss")
                        return img_adv, save_checkpoint(f"_step_{step}_early.pth")

                    # DDP averages gradients, so compensate for that factor here.
                    loss = world_size * (
                        edit_sum / mask_count + perturb_sum / unmasked_count
                    )
                    scaler.scale(loss).backward()
                    scaler.step(self.optimizer)
                    scaler.update()

                    global_step += 1
                    if rank == 0:
                        if wandb_run is not None:
                            wandb_run.log(
                                {
                                    "train/loss": loss_value,
                                    "train/edit_loss": edit_loss,
                                    "train/perturbation_loss": perturbation_loss,
                                    "train/epoch": epoch_i + 1,
                                },
                                step=global_step,
                            )
                        pbar.set_description_str(
                            f"Loss: {loss_value:.3f} Edit: {edit_loss:.3f} "
                            f"Perturbation: {perturbation_loss:.3f}"
                        )

        return img_adv, save_checkpoint("_final.pth")

    def edit_image(
        self,
        prompt,
        img,
        img_mask,
        num_inf=30,
        SEED=5,
        generator=None,
    ):
        """Edit image using the diffusion model."""
        strength = 1.0
        guidance_scale = 7.5
        self.generator.manual_seed(SEED)

        edited_image = self.attack_model.model(
            prompt=prompt,
            image=img,
            mask_image=img_mask,
            eta=1,
            num_inference_steps=num_inf,
            guidance_scale=guidance_scale,
            strength=strength,
            generator=self.generator,
        ).images

        return edited_image
