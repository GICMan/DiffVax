#!/usr/bin/env python3
"""Train DiffVax immunization model."""

import argparse
import os
import sys
from contextlib import nullcontext

import torch
import torch.distributed as dist
import yaml

# Add src to path for package imports
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
sys.path.insert(0, os.path.join(_project_root, "src"))

from diffvax.attack import Attack  # noqa: E402
from diffvax.immunization import DiffVaxImmunization  # noqa: E402
from diffvax.utils import (  # noqa: E402
    ensure_dataset_in_data_dir,
    get_train_val_image_prompt_list,
    load_image,
    prepare_mask_and_masked_image,
)


class ImagePromptDataset(torch.utils.data.Dataset):
    """Load image/mask pairs on CPU, only when the rank's sampler requests them."""

    def __init__(self, image_prompt_list, config, data_dir):
        if not config["train_all"]:
            indices = config["image_index_list"]
            image_prompt_list = [image_prompt_list[i] for i in indices]
        self.samples = [
            (os.path.splitext(record["image"])[0], prompt)
            for record in image_prompt_list
            for prompt in record["prompts"]
        ]
        self.data_dir = data_dir
        self.image_dirs = {
            "images_subdir": config.get("images_subdir", "train/images"),
            "masks_subdir": config.get("masks_subdir", "train/masks"),
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_name, prompt = self.samples[index]
        image = load_image(image_name, self.data_dir, **self.image_dirs)
        mask = load_image(image_name, self.data_dir, is_mask=True, **self.image_dirs)
        mask_tensor, masked_image, _ = prepare_mask_and_masked_image(image, mask)
        return masked_image.squeeze(0).half(), mask_tensor.squeeze(0).half(), prompt


def immunize_image_list(
    image_prompt_list, config, data_dir, output_dir, wandb_run=None
):
    dataset = ImagePromptDataset(image_prompt_list, config, data_dir)
    if not len(dataset):
        raise ValueError("The selected training images have no prompts")

    attack_model = Attack(config["attack_model_link"])
    pipeline = attack_model.model
    for module in (pipeline.vae, pipeline.unet, pipeline.text_encoder):
        module.eval().requires_grad_(False)

    immunization_mdl = DiffVaxImmunization(attack_model, config, output_dir=output_dir)
    _, checkpoint_path = immunization_mdl.train_immunization_all_images_batch(
        dataset=dataset,
        alpha=config["alpha"],
        iter_num=config["iter_num"],
        batch_size=config["batch_size"],
        wandb_run=wandb_run,
    )
    return checkpoint_path


def main():
    parser = argparse.ArgumentParser(description="Train DiffVax immunization model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train.yml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Path to dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Path to output directory",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Track training in Weights & Biases"
    )
    parser.add_argument("--wandb-project", help="Override project_name from the config")
    parser.add_argument("--wandb-run-name", help="Set the W&B display name")
    parser.add_argument("--local-rank", "--local_rank", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.wandb and (args.wandb_project or args.wandb_run_name):
        parser.error("--wandb-project and --wandb-run-name require --wandb")

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank or 0))
    if distributed:
        if not 0 <= local_rank < torch.cuda.device_count():
            parser.error(f"LOCAL_RANK={local_rank} has no visible CUDA device")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    try:
        train(args, parser, config, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def train(args, parser, config, world_size):
    distributed = dist.is_initialized()
    is_main = not distributed or dist.get_rank() == 0
    config["data_dir"] = args.data_dir
    config["output_dir"] = args.output_dir
    config["world_size"] = world_size
    config["global_batch_size"] = config["batch_size"] * world_size

    # All local ranks share the dataset directory.
    if is_main:
        print(
            f"Training on {world_size} GPU(s): {config['batch_size']} samples per GPU, "
            f"up to {config['global_batch_size']} per step",
            flush=True,
        )
        ensure_dataset_in_data_dir(
            repo_id="ozdentarikcan/DiffVaxDataset", data_dir=args.data_dir
        )
    if distributed:
        dist.barrier(device_ids=[torch.cuda.current_device()])
    train_list, _ = get_train_val_image_prompt_list(args.data_dir)

    run_context = nullcontext()
    if args.wandb and is_main:
        try:
            import wandb
        except ModuleNotFoundError as exc:
            if exc.name != "wandb":
                raise
            parser.error("--wandb requires the W&B extra; use uv run --extra wandb")
        os.makedirs(args.output_dir, exist_ok=True)
        run_context = wandb.init(
            project=args.wandb_project or config.get("project_name", "diffvax"),
            name=args.wandb_run_name,
            config=config,
            dir=args.output_dir,
        )

    with run_context as wandb_run:
        immunization_model_path = immunize_image_list(
            train_list, config, args.data_dir, args.output_dir, wandb_run=wandb_run
        )
        if wandb_run is not None:
            wandb_run.summary["checkpoint_path"] = immunization_model_path
    if is_main:
        print(f"Model saved to: {immunization_model_path}")


if __name__ == "__main__":
    main()
