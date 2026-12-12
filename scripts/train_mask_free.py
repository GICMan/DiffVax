#!/usr/bin/env python3
"""Train a mask-free DiffVax prototype on UltraEdit with frozen FLUX.2 klein."""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
MODEL_REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"
GIB = 1024**3
LOSS_KEYS = ("loss", "edit_loss", "fidelity_mae")
ATTENTION_METRIC_KEYS = (
    "attention_loss",
    "attention_mass_kl",
    "attention_flat_loss",
    "attention_clean_mass",
    "attention_target_mass",
    "attention_reference_mass",
    "attention_uniform_kl",
)
LATENT_ALIGNMENT_METRICS = ("latent_abs_cosine", "latent_norm_ratio")
LATENT_OBJECTIVE_METRICS = {
    "orthogonal-latent": (*LATENT_ALIGNMENT_METRICS, "latent_norm_loss"),
    "orthogonal-clean-edit": (
        *LATENT_ALIGNMENT_METRICS,
        "latent_norm_loss",
        "latent_clean_edit_abs_cosine",
    ),
    "subspace-latent": (
        *LATENT_ALIGNMENT_METRICS,
        "latent_norm_loss",
        "latent_subspace_energy",
        "latent_centered_norm",
    ),
    "subspace-orthogonal-latent": (
        *LATENT_ALIGNMENT_METRICS,
        "latent_norm_loss",
        "latent_projected_abs_cosine",
        "latent_projected_protected_norm",
        "latent_projected_clean_norm",
    ),
    "latent-distance": (*LATENT_ALIGNMENT_METRICS, "latent_rms_distance"),
    "neighbor-latent": (
        "latent_neighbor_cosine",
        "latent_source_cosine",
        "latent_norm_ratio",
        "latent_norm_loss",
    ),
}
LATENT_METRIC_KEYS = set().union(*LATENT_OBJECTIVE_METRICS.values())
EDIT_OBJECTIVES = {
    "gray-latent-mse": "terminal gray-latent MSE",
    "gray-rgb-l1": "decoded RGB L1 to gray (VAE space)",
    "clean-rgb-l1": "decoded RGB L1 to the original clean input (VAE space)",
    "orthogonal-latent": "squared cosine to clean latent",
    "orthogonal-clean-edit": "squared cosine to paired clean terminal edit latent",
    "subspace-latent": "centered energy fraction in a fixed latent subspace",
    "subspace-orthogonal-latent": "squared cosine to clean latent in a fixed subspace",
    "latent-distance": "negative RMS distance to the clean source latent",
    "neighbor-latent": "one minus cosine to a fixed random clean neighbor latent",
    "attention-only": "sampled reference attention loss",
}
PREVIEW_STEPS = 24
PREVIEW_GUIDANCE = 4.0
PREVIEW_SEED = 17


def sample_rows(data_dir, count, seed, split_name="train", *, unique_sources=False):
    split = data_dir / split_name
    with (split / "metadata.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if unique_sources:
        rows = list({row["source_sha256"]: row for row in reversed(rows)}.values())
    if len(rows) < count:
        raise ValueError(
            f"Requested {count} {split_name} rows; only {len(rows)} are available"
        )
    return split, random.Random(seed).sample(rows, count)


def sample_neighbor_rows(split, source_rows, seed):
    """Choose one fixed, uniform non-self target per distinct source hash."""
    pool = {}
    with (split / "metadata.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                pool.setdefault(row["source_sha256"], row)
    hashes = sorted(pool)
    if len(hashes) < 2:
        raise ValueError("neighbor-latent requires at least two distinct train images")
    indices = {digest: index for index, digest in enumerate(hashes)}
    neighbors = {}
    for digest in dict.fromkeys(row["source_sha256"] for row in source_rows):
        # Independent of the sampled subset, rank, and row/epoch order.
        slot = random.Random(f"{seed}:{digest}").randrange(len(hashes) - 1)
        slot += int(slot >= indices[digest])
        neighbors[digest] = pool[hashes[slot]]
    return neighbors


def shard_rows(rows, rank, world_size, batch_size=1, *, pad=False):
    """Use full per-GPU batches; optionally repeat the first rows to fill the tail."""
    global_batch_size = world_size * batch_size
    if len(rows) < global_batch_size:
        raise ValueError(
            f"Need at least {global_batch_size} training rows, got {len(rows)}"
        )
    if pad:
        padding = -len(rows) % global_batch_size
        rows = [*rows, *rows[:padding]]
    usable = len(rows) // global_batch_size * global_batch_size
    return rows[rank:usable:world_size]


def epoch_record(totals, step, steps_per_epoch, global_batch_size):
    count = (step - 1) % steps_per_epoch + 1
    return {
        "epoch": (step - 1) // steps_per_epoch + 1,
        "optimizer_step": step,
        "updates": count,
        "examples": count * global_batch_size,
        "examples_seen": step * global_batch_size,
        "complete": count == steps_per_epoch,
        **{name: total / count for name, total in totals.items()},
    }


def load_cases(data_dir, path, split_name="train", *, require_novel=True):
    """Resolve fixed experiment IDs against the requested split's manifest."""
    split = data_dir / split_name
    with (split / "metadata.jsonl").open(encoding="utf-8") as file:
        rows = {
            row["source_sha256"]: row
            for line in file
            if line.strip()
            for row in [json.loads(line)]
        }
    definitions = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    ids, sources = set(), set()
    for case in definitions:
        case_id, digest = case["id"], case["source_sha256"]
        if not re.fullmatch(r"[a-z0-9_-]+", case_id) or case_id in ids:
            raise ValueError(f"Invalid or duplicated case ID: {case_id}")
        if digest in sources or digest not in rows:
            raise ValueError(
                f"Repeated source or source absent from {split_name} split: {digest}"
            )
        row = {**rows[digest], "id": case_id}
        if require_novel:
            novel = case.get("novel_prompt", "")
            if not novel.strip() or novel == row["edit_prompt"]:
                raise ValueError(
                    f"Case {case_id} needs a distinct, nonempty novel prompt"
                )
            row["novel_prompt"] = novel
        cases.append(row)
        ids.add(case_id)
        sources.add(digest)
    if not cases:
        raise ValueError("The case list is empty")
    return split, cases


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data/ultraedit_freeform"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--flux-model", default=MODEL_ID, help="Hub ID or local model path"
    )
    parser.add_argument("--flux-revision", help="Optional FLUX model revision")
    parser.add_argument(
        "--init-checkpoint", type=Path, help="NestedUNet weights; default scratch"
    )
    parser.add_argument(
        "--steps", type=int, default=1, help="DiffVax optimizer updates"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        help="Wall-time limit including model load, checked after each update",
    )
    parser.add_argument(
        "--checkpoint-every-seconds",
        type=float,
        help="Periodically replace latest_diffvax.pth with current weights",
    )
    parser.add_argument(
        "--denoise-steps",
        type=int,
        default=1,
        help="FLUX denoising steps per optimizer update",
    )
    parser.add_argument(
        "--uncheckpointed-flux-blocks",
        type=int,
        default=0,
        help="Save the last N FLUX single-stream block activations per denoise step",
    )
    parser.add_argument(
        "--samples", type=int, default=1, help="Training rows to sample and cycle"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Images per GPU per optimizer update"
    )
    parser.add_argument(
        "--cases", type=Path, help="Use a fixed case list instead of --samples"
    )
    parser.add_argument(
        "--pad-last-batch",
        action="store_true",
        help="Repeat rows to fill the final DDP batch rather than drop the tail",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Log training to Weights & Biases"
    )
    parser.add_argument("--wandb-project", default="diffvax")
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-resume-id", help="Append to this existing W&B run")
    parser.add_argument(
        "--epoch-offset",
        type=int,
        default=0,
        help="Completed epochs before a weights-only continuation",
    )
    parser.add_argument(
        "--epoch-preview-samples",
        type=int,
        default=0,
        help="Fixed validation sources to render after each full epoch (0 disables)",
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--epsilon-px", type=float, default=8.0, help="RGB L-inf budget on 0–255"
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--fidelity-weight", type=float, default=5.0)
    parser.add_argument(
        "--edit-objective",
        choices=EDIT_OBJECTIVES,
        default="gray-latent-mse",
        help="Select the FLUX rollout objective",
    )
    parser.add_argument(
        "--latent-norm-weight",
        type=float,
        default=1.0,
        help="Relative norm penalty for latent objectives that use it (0 off)",
    )
    parser.add_argument("--subspace-artifact", type=Path)
    parser.add_argument("--subspace-basis", choices=("pca", "random"))
    parser.add_argument(
        "--orthogonal-every-step",
        action="store_true",
        help="Average orthogonal and norm losses over all post-Euler latents",
    )
    parser.add_argument(
        "--attention-weight",
        type=float,
        default=0.0,
        help="Weight of the reference-attention auxiliary loss (0 disables)",
    )
    parser.add_argument(
        "--attention-uniform-weight",
        type=float,
        default=1.0,
        help="Within-reference flattening weight (0 keeps only the mass target)",
    )
    parser.add_argument(
        "--attention-alpha",
        type=float,
        default=0.5,
        help="Target fraction of non-reference mass to redirect to the reference",
    )
    parser.add_argument(
        "--attention-warmup",
        type=int,
        default=0,
        help="Updates to ramp alpha from min(alpha, 0.10) to the requested value",
    )
    parser.add_argument("--attention-queries", type=int, default=32)
    parser.add_argument("--attention-blocks-per-step", type=int, default=3)
    parser.add_argument(
        "--attention-gradient-check",
        action="store_true",
        help="Check isolated attention gradients on the first step (one GPU only)",
    )
    parser.add_argument("--max-text-length", type=int, default=128)
    parser.add_argument("--text-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=5)
    args = parser.parse_args(argv)
    if args.epoch_offset < 0 or (args.epoch_offset and not args.init_checkpoint):
        parser.error("--epoch-offset must be nonnegative and needs a weight checkpoint")
    if args.wandb_resume_id and not (args.wandb and args.epoch_offset):
        parser.error("--wandb-resume-id needs --wandb and a positive --epoch-offset")
    if min(args.steps, args.denoise_steps, args.samples, args.max_text_length) < 1:
        parser.error(
            "Optimizer steps, denoise steps, samples, and text length must be positive"
        )
    if args.epoch_preview_samples < 0:
        parser.error("--epoch-preview-samples must be nonnegative")
    if args.uncheckpointed_flux_blocks < 0:
        parser.error("--uncheckpointed-flux-blocks must be nonnegative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.size < 32 or args.size % 16:
        parser.error("--size must be at least 32 and divisible by 16")
    if not (0 < args.epsilon_px <= 255 and 0 < args.lr < math.inf):
        parser.error("Invalid perturbation budget or learning rate")
    if not 0 <= args.fidelity_weight < math.inf:
        parser.error("--fidelity-weight must be nonnegative and finite")
    if not 0 <= args.latent_norm_weight < math.inf:
        parser.error("--latent-norm-weight must be nonnegative and finite")
    if args.edit_objective in {"subspace-latent", "subspace-orthogonal-latent"}:
        if not (
            args.subspace_artifact and args.subspace_basis and args.denoise_steps == 4
        ):
            parser.error(
                "Subspace objectives need an artifact, basis, and a four-step rollout"
            )
    elif args.subspace_artifact or args.subspace_basis:
        parser.error("Subspace flags require a subspace objective")
    if args.orthogonal_every_step and args.edit_objective != "orthogonal-latent":
        parser.error("--orthogonal-every-step requires orthogonal-latent")
    if not all(
        0 <= weight < math.inf
        for weight in (args.attention_weight, args.attention_uniform_weight)
    ):
        parser.error("Attention weights must be nonnegative and finite")
    if args.attention_weight and args.edit_objective not in {
        "orthogonal-latent",
        "attention-only",
    }:
        parser.error("Attention loss requires orthogonal-latent or attention-only")
    if args.edit_objective == "attention-only" and not args.attention_weight:
        parser.error("attention-only requires a positive --attention-weight")
    if not 0 < args.attention_alpha < 1 or args.attention_warmup < 0:
        parser.error("Use 0 < attention-alpha < 1 and a nonnegative warmup")
    if args.attention_weight and not (
        1 <= args.attention_blocks_per_step <= 10
        and 1 <= args.attention_queries <= (args.size // 16) ** 2
    ):
        parser.error("Invalid attention block or query count")
    if args.attention_gradient_check and not args.attention_weight:
        parser.error("--attention-gradient-check requires a positive attention weight")
    for name in ("max_seconds", "checkpoint_every_seconds"):
        value = getattr(args, name)
        if value is not None and not 0 < value < math.inf:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    return args


def aggregate_step(metrics, stop, device, rank, world_size):
    import torch
    import torch.distributed as dist

    if world_size == 1:
        return metrics, stop
    reductions = {
        **dict.fromkeys(LOSS_KEYS, "mean"),
        **dict.fromkeys((key for key in metrics if key in LATENT_METRIC_KEYS), "mean"),
        **dict.fromkeys(
            (key for key in ATTENTION_METRIC_KEYS if key in metrics), "mean"
        ),
        "max_delta_px": "max",
        "editor_condition_grad_norm": "min",
        "editor_rgb_grad_norm": "min",
        "diffvax_grad_norm": "min",
        "max_final_weight_update": "min",
        "peak_allocated_gib": "max",
        "peak_reserved_gib": "max",
        "seconds": "max",
    }
    local = torch.tensor(
        [*(metrics[key] for key in reductions), float(stop)],
        device=device,
        dtype=torch.float64,
    )
    gathered = torch.empty(world_size * local.numel(), device=device, dtype=local.dtype)
    dist.all_gather_into_tensor(gathered, local)
    gathered = gathered.view(world_size, -1)
    stop = bool(gathered[0, -1].item())
    if rank != 0:
        return None, stop
    columns = zip(reductions.items(), gathered[:, :-1].cpu().T.tolist())
    reducers = {
        "min": min,
        "max": max,
        "mean": lambda values: sum(values) / len(values),
    }
    return {
        "step": metrics["step"],
        **{key: reducers[op](values) for (key, op), values in columns},
    }, stop


def save_weights(model, path):
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(model.network.state_dict(), tmp)
    tmp.replace(path)


def save_epoch_previews(model, pipe, cases, settings, cache, epoch):
    import torch
    from torchvision.transforms.functional import pil_to_tensor, to_pil_image

    split, rows = cases
    root, size, device, text_device = settings
    preview_dir = root / "epoch_previews" / f"epoch_{epoch:04d}"
    preview_dir.mkdir(parents=True)
    previews = []
    model.eval()
    try:
        with torch.inference_mode():
            if "" not in cache:
                cache[""], _ = pipe.encode_prompt("", device=text_device)
            for index, row in enumerate(rows, start=1):
                with Image.open(split / row["file_name"]) as image:
                    clean = ImageOps.fit(
                        image.convert("RGB"), (size, size), Image.Resampling.LANCZOS
                    )
                rgb = pil_to_tensor(clean).unsqueeze(0).to(device, torch.float32) / 255
                pixels = (model(rgb)[0] * 255).round().to(torch.uint8).cpu()
                protected = to_pil_image(pixels)
                prompt = row["edit_prompt"]
                if prompt not in cache:
                    cache[prompt], _ = pipe.encode_prompt(prompt, device=text_device)

                def edit(image):
                    return pipe(
                        image=image,
                        prompt_embeds=cache[prompt].to(device),
                        negative_prompt_embeds=cache[""].to(device),
                        width=size,
                        height=size,
                        num_inference_steps=PREVIEW_STEPS,
                        guidance_scale=PREVIEW_GUIDANCE,
                        generator=torch.Generator(device=device).manual_seed(
                            PREVIEW_SEED
                        ),
                    ).images[0]

                clean_edit_key = ("clean_edit", index)
                if clean_edit_key not in cache:
                    cache[clean_edit_key] = edit(clean)
                edited = edit(protected)
                panels = (
                    ("Clean input", clean),
                    ("Protected input", protected),
                    ("Edit on clean", cache[clean_edit_key]),
                    ("Edit on protected", edited),
                )
                grid = Image.new("RGB", (len(panels) * size, size + 22), "#202020")
                draw = ImageDraw.Draw(grid)
                for column, (label, image) in enumerate(panels):
                    grid.paste(image, (column * size, 22))
                    draw.text((column * size + 4, 4), label, fill="white")
                path = preview_dir / f"case_{index:02d}.png"
                grid.save(path)
                previews.append(
                    (path, f"Case {index} | seed {PREVIEW_SEED} | {prompt}")
                )
    finally:
        model.train()
    return previews


def publish_wandb_checkpoint(run, output_dir):
    import wandb

    artifact = wandb.Artifact(f"mask-free-diffvax-{run.id}", type="model")
    for name in (
        "mask_free_diffvax.pth",
        "initial_diffvax.pth",
        "summary.json",
        "epoch_preview_cases.json",
        "training_rows.jsonl",
        "neighbor_pairs.jsonl",
    ):
        path = output_dir / name
        if path.exists():
            artifact.add_file(str(path), name=name)
    run.log_artifact(artifact, aliases=["final", "latest"])


def train(args, split, rows, device, rank, world_size, started, run=None):
    import torch
    import torch.distributed as dist
    from diffusers import Flux2KleinPipeline
    from torch.nn.parallel import DistributedDataParallel
    from torchvision.transforms.functional import pil_to_tensor, to_pil_image

    sys.path.insert(0, str(ROOT / "src"))
    from diffvax.mask_free import (
        FluxRollout,
        MaskFreeDiffVax,
        enable_flux_checkpointing,
        latent_alignment,
        latent_cosine_objective,
        latent_rms_distance,
        latent_subspace_alignment,
        latent_subspace_energy,
        orthogonal_rollout_objective,
    )
    from diffvax.mask_free_attention import BLOCKS, RoutingProbe

    if args.attention_gradient_check and world_size != 1:
        raise ValueError("The separate attention gradient check is for one GPU only")
    routing_rng = random.Random(args.seed + 100)
    routing_queue = {pos: [] for pos in range(args.denoise_steps)}
    positions = []
    batch_size = args.batch_size
    global_batch_size = world_size * batch_size
    local_rows = shard_rows(rows, rank, world_size, batch_size, pad=args.pad_last_batch)
    steps_per_epoch = len(local_rows) // batch_size
    step_offset = args.epoch_offset * steps_per_epoch
    epoch_slots = steps_per_epoch * global_batch_size
    used_rows = rows[:epoch_slots]
    padding_per_epoch = epoch_slots - len(used_rows)
    row_order = used_rows.copy()
    orthogonal = args.edit_objective == "orthogonal-latent"
    paired_edit = args.edit_objective == "orthogonal-clean-edit"
    neighbor_objective = args.edit_objective == "neighbor-latent"
    projected_orthogonal = args.edit_objective == "subspace-orthogonal-latent"
    subspace_objective = (
        projected_orthogonal or args.edit_objective == "subspace-latent"
    )
    norm_regularized = (
        orthogonal or paired_edit or neighbor_objective or subspace_objective
    )
    neighbors = (
        sample_neighbor_rows(split, used_rows, args.seed) if neighbor_objective else {}
    )
    if rank == 0 and neighbor_objective:
        manifest = args.output_dir / "neighbor_pairs.jsonl"
        with manifest.open("x", encoding="utf-8") as file:
            for source_hash, neighbor in neighbors.items():
                record = {
                    "source_sha256": source_hash,
                    "neighbor_sha256": neighbor["source_sha256"],
                    "neighbor_file_name": neighbor["file_name"],
                }
                print(json.dumps(record), file=file)
    if rank == 0 and args.pad_last_batch:
        training_manifest = args.output_dir / "training_rows.jsonl"
        with training_manifest.open("x", encoding="utf-8") as file:
            for row in used_rows:
                print(json.dumps(row, allow_nan=False), file=file)
    epoch_rng = random.Random(args.seed)
    if args.epoch_offset and not args.cases:
        # Reproduce the in-place shuffles up to the first epoch of this segment.
        for _ in range(args.epoch_offset):
            epoch_rng.shuffle(row_order)
        local_rows = shard_rows(
            row_order, rank, world_size, batch_size, pad=args.pad_last_batch
        )
    preview_cases = None
    preview_cache = {}
    if rank == 0 and args.epoch_preview_samples:
        preview_cases = sample_rows(
            args.data_dir,
            args.epoch_preview_samples,
            PREVIEW_SEED,
            "validation",
            unique_sources=True,
        )
        manifest = {
            "split": "validation",
            "seed": PREVIEW_SEED,
            "steps": PREVIEW_STEPS,
            "guidance": PREVIEW_GUIDANCE,
            "cases": preview_cases[1],
        }
        (args.output_dir / "epoch_preview_cases.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    text_device = torch.device("cpu") if args.text_device == "cpu" else device
    noise_seed = args.seed + rank + args.epoch_offset * world_size
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    revision = args.flux_revision or (
        MODEL_REVISION if args.flux_model == MODEL_ID else None
    )
    if subspace_objective:
        artifact = torch.load(
            args.subspace_artifact, map_location="cpu", weights_only=True
        )
        expected = {
            key: getattr(args, key)
            for key in ("flux_model", "size", "max_text_length", "denoise_steps")
        }
        expected["flux_revision"] = revision
        if any(
            artifact["settings"].get(key) != value for key, value in expected.items()
        ):
            raise ValueError(
                "Subspace artifact settings do not match the training rollout"
            )
        subspace_mean = artifact["mean"].to(device)
        subspace_basis = artifact["bases"][args.subspace_basis].to(device)
        del artifact
    print(f"Rank {rank}: loading frozen FLUX from {args.flux_model}", flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(
        args.flux_model, revision=revision, dtype=torch.bfloat16
    )
    pipe.transformer.to(device).eval().requires_grad_(False)
    pipe.vae.to(device).eval().requires_grad_(False)
    pipe.text_encoder.to(text_device).eval().requires_grad_(False)
    enable_flux_checkpointing(pipe.transformer, args.uncheckpointed_flux_blocks)
    pipe.vae.enable_gradient_checkpointing()
    pipe.set_progress_bar_config(disable=True)
    editor = FluxRollout(
        pipe, device, text_device, args.max_text_length, args.denoise_steps
    )

    model = MaskFreeDiffVax(args.epsilon_px).to(device).train()
    if args.init_checkpoint:
        model.network.load_state_dict(
            torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        )
    if world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        forward_model = DistributedDataParallel(model, device_ids=[device.index])
    else:
        forward_model = model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    initial_checkpoint = args.output_dir / "initial_diffvax.pth"
    if rank == 0:
        save_weights(model, initial_checkpoint)

    def load_image(row):
        with Image.open(split / row["file_name"]) as image:
            image = ImageOps.fit(
                image.convert("RGB"), (args.size, args.size), Image.Resampling.LANCZOS
            )
            return pil_to_tensor(image)

    def load_batch(batch_rows):
        pixels = torch.stack([load_image(row) for row in batch_rows])
        return pixels.to(device, torch.float32) / 255

    attention_only = args.edit_objective == "attention-only"
    latent_metric_keys = LATENT_OBJECTIVE_METRICS.get(args.edit_objective, ())
    decode_rgb = args.edit_objective in {"clean-rgb-l1", "gray-rgb-l1"}
    gray_latent = (
        editor.gray_target(load_batch(local_rows[:1]))
        if args.edit_objective == "gray-latent-mse"
        else None
    )
    clean_targets = {}

    def clean_target_for(batch_rows, rgb=None):
        key = tuple(row["file_name"] for row in batch_rows)
        target = clean_targets.get(key)
        if target is None:
            target = editor.image_target(load_batch(batch_rows) if rgb is None else rgb)
            if args.cases:
                clean_targets[key] = target
        return target

    sigmas = editor.sigmas.tolist()
    if rank == 0:
        print(
            f"Training FLUX sigmas: {sigmas}; global batch size: {global_batch_size}",
            flush=True,
        )
    if run is not None:
        run.config.update(
            {
                "rollout_sigmas": sigmas,
                "steps_per_epoch": steps_per_epoch,
                "global_batch_size": global_batch_size,
                "training_rows": len(used_rows),
                "padding_per_epoch": padding_per_epoch,
            }
        )
        run.define_metric("optimizer_step")
        run.define_metric("epoch_index")
        run.define_metric("examples_seen")
        for scope in ("train", "epoch", "partial_epoch"):
            run.define_metric(f"{scope}/*", step_metric="examples_seen")
    peak_allocated = peak_reserved = 0.0
    last_checkpoint_time = time.monotonic()
    last_prompt = last_text = None
    text_cache = {}
    epoch_keys = (
        LOSS_KEYS
        + latent_metric_keys
        + (ATTENTION_METRIC_KEYS if args.attention_weight else ())
    )
    totals = dict.fromkeys(epoch_keys, 0.0)

    def log_epoch(epoch_log, step, previews=False):
        record = epoch_record(
            totals, step + step_offset, steps_per_epoch, global_batch_size
        )
        if previews:
            preview_start = time.monotonic()
            images = save_epoch_previews(
                model,
                pipe,
                preview_cases,
                (args.output_dir, args.size, device, text_device),
                preview_cache,
                record["epoch"],
            )
            record["preview_seconds"] = time.monotonic() - preview_start
        print(json.dumps(record, allow_nan=False), file=epoch_log, flush=True)
        print(f"Epoch: {json.dumps(record, allow_nan=False)}", flush=True)
        if run is not None:
            scope = "epoch" if record["complete"] else "partial_epoch"
            payload = {
                "optimizer_step": record["optimizer_step"],
                "epoch_index": record["epoch"],
                "examples_seen": record["examples_seen"],
                **{
                    f"{scope}/{key}": value
                    for key, value in record.items()
                    if key
                    not in {"epoch", "optimizer_step", "examples_seen", "complete"}
                },
            }
            if previews:
                import wandb

                payload["epoch/previews"] = [
                    wandb.Image(str(path), caption=caption) for path, caption in images
                ]
            run.log(payload)

    with ExitStack() as stack:
        log = epoch_log = None
        if rank == 0:
            log = stack.enter_context(
                (args.output_dir / "steps.jsonl").open("x", encoding="utf-8")
            )
            epoch_log = stack.enter_context(
                (args.output_dir / "epochs.jsonl").open("x", encoding="utf-8")
            )
        rank_log = None
        if world_size > 1:
            rank_log = stack.enter_context(
                (args.output_dir / f"steps.rank{rank}.jsonl").open(
                    "x", encoding="utf-8"
                )
            )
        for step in range(1, args.steps + 1):
            offset = (step - 1) % steps_per_epoch
            if offset == 0 and step > 1 and not args.cases:
                epoch_rng.shuffle(row_order)
                local_rows = shard_rows(
                    row_order, rank, world_size, batch_size, pad=args.pad_last_batch
                )
            batch_rows = local_rows[offset * batch_size : (offset + 1) * batch_size]
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            clean = load_batch(batch_rows)
            clean_target = (
                clean_target_for(batch_rows, clean)
                if latent_metric_keys or args.attention_weight
                else None
            )
            if neighbor_objective:
                neighbor_rows = [neighbors[row["source_sha256"]] for row in batch_rows]
                neighbor_target = clean_target_for(neighbor_rows)
            sources = tuple(row["file_name"] for row in batch_rows)
            prompts = tuple(row["edit_prompt"] for row in batch_rows)
            if prompts != last_prompt:
                if prompts in text_cache:
                    last_text = text_cache[prompts]
                else:
                    last_text = editor.encode_prompt(list(prompts))
                    if args.cases:
                        text_cache[prompts] = last_text
                last_prompt = prompts
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                protected = forward_model(clean)
            editor_input = protected.view_as(protected)
            editor_input.retain_grad()
            routing = None
            if args.attention_weight:
                if not positions:
                    positions = list(range(args.denoise_steps))
                    routing_rng.shuffle(positions)
                position = positions.pop()
                block_queue = routing_queue[position]
                selected = []
                while len(selected) < args.attention_blocks_per_step:
                    if not block_queue:
                        block_queue.extend(BLOCKS)
                        routing_rng.shuffle(block_queue)
                    block = block_queue.pop()
                    if block not in selected:
                        selected.append(block)
                if args.attention_gradient_check and step == 1:
                    position = max(position, 1) if args.denoise_steps > 1 else 0
                    selected = [("dual", 4), ("single", 10)]
                alpha = args.attention_alpha
                if args.attention_warmup:
                    fraction = min(1.0, (step - 1) / args.attention_warmup)
                    alpha = min(alpha, 0.1) + fraction * (alpha - min(alpha, 0.1))
                routing = RoutingProbe(
                    (position,),
                    tuple(selected),
                    args.attention_queries,
                    clean_target,
                    alpha,
                    args.attention_uniform_weight,
                )
            step_latents = [] if args.orthogonal_every_step else None
            if paired_edit:
                clean_edit_target = editor.paired_clean_edit_target(
                    clean, last_text, generator
                )
            prediction, condition = editor.predict(
                editor_input,
                last_text,
                generator,
                decode_rgb=decode_rgb,
                routing=routing,
                on_step=step_latents.append if step_latents is not None else None,
            )
            if not condition.requires_grad:
                raise RuntimeError(
                    f"Rank {rank}: detached editor condition at step {step}"
                )
            condition.retain_grad()
            latent_metrics = {}
            if latent_metric_keys:
                if norm_regularized:
                    target = neighbor_target if neighbor_objective else clean_target
                    if paired_edit:
                        paired_cosine, _ = latent_alignment(
                            prediction, clean_edit_target
                        )
                        cosine, norm_ratio = latent_alignment(prediction, target)
                        norm_loss = (norm_ratio - 1).square().mean()
                        edit_loss = (
                            paired_cosine.square().mean()
                            + args.latent_norm_weight * norm_loss
                        )
                        latent_metrics["latent_clean_edit_abs_cosine"] = (
                            paired_cosine.detach().abs().mean().item()
                        )
                        del paired_cosine, clean_edit_target
                    elif projected_orthogonal:
                        projected_cos, protected_norm, clean_norm = (
                            latent_subspace_alignment(
                                prediction, target, subspace_mean, subspace_basis
                            )
                        )
                        cosine, norm_ratio = latent_alignment(prediction, target)
                        norm_loss = (norm_ratio - 1).square().mean()
                        edit_loss = (
                            projected_cos.square().mean()
                            + args.latent_norm_weight * norm_loss
                        )
                        latent_metrics.update(
                            latent_projected_abs_cosine=projected_cos.detach()
                            .abs()
                            .mean()
                            .item(),
                            latent_projected_protected_norm=protected_norm.detach()
                            .mean()
                            .item(),
                            latent_projected_clean_norm=clean_norm.mean().item(),
                        )
                        del projected_cos, protected_norm, clean_norm
                    elif subspace_objective:
                        energy, centered_norm = latent_subspace_energy(
                            prediction, subspace_mean, subspace_basis
                        )
                        cosine, norm_ratio = latent_alignment(prediction, target)
                        norm_loss = (norm_ratio - 1).square().mean()
                        edit_loss = energy.mean() + args.latent_norm_weight * norm_loss
                        latent_metrics.update(
                            latent_subspace_energy=energy.detach().mean().item(),
                            latent_centered_norm=centered_norm.detach().mean().item(),
                        )
                        del energy, centered_norm
                    elif step_latents is not None:
                        edit_loss, cosine, norm_ratio, norm_loss = (
                            orthogonal_rollout_objective(
                                step_latents, target, args.latent_norm_weight
                            )
                        )
                        del step_latents
                    else:
                        edit_loss, cosine, norm_ratio, norm_loss = (
                            latent_cosine_objective(
                                prediction,
                                target,
                                args.latent_norm_weight,
                                align=neighbor_objective,
                            )
                        )
                    latent_metrics["latent_norm_loss"] = norm_loss.detach().item()
                    del norm_loss
                else:
                    edit_loss = -latent_rms_distance(prediction, clean_target).mean()
                    latent_metrics["latent_rms_distance"] = -edit_loss.detach().item()
                    cosine, norm_ratio = latent_alignment(
                        prediction.detach(), clean_target
                    )
                if neighbor_objective:
                    source_cosine, _ = latent_alignment(
                        prediction.detach(), clean_target
                    )
                    latent_metrics.update(
                        latent_neighbor_cosine=cosine.detach().mean().item(),
                        latent_source_cosine=source_cosine.mean().item(),
                    )
                else:
                    latent_metrics["latent_abs_cosine"] = (
                        cosine.detach().abs().mean().item()
                    )
                latent_metrics["latent_norm_ratio"] = norm_ratio.detach().mean().item()
                del cosine, norm_ratio
            elif args.edit_objective == "clean-rgb-l1":
                edit_loss = torch.nn.functional.l1_loss(prediction, 2 * clean - 1)
            elif decode_rgb:
                edit_loss = prediction.abs().mean()
            elif attention_only:
                edit_loss = None  # Computed by the routing probe below.
            else:
                edit_loss = torch.nn.functional.mse_loss(
                    prediction, gray_latent.expand_as(prediction)
                )
            delta = (protected - clean).abs()
            fidelity_loss = delta.mean()
            loss = args.fidelity_weight * fidelity_loss
            if edit_loss is not None:
                loss = loss + edit_loss
            attention_metrics = {}
            if routing is not None:
                attention_loss, attention_metrics = routing.loss_and_metrics()
                loss = loss + args.attention_weight * attention_loss
                if attention_only:
                    edit_loss = attention_loss
                attention_metrics.update(
                    attention_loss=attention_loss.item(),
                    attention_position=position,
                    attention_blocks=selected,
                    attention_alpha=alpha,
                )
                if args.attention_gradient_check and step == 1:
                    weight = model.network.final.weight
                    attention_rgb, attention_final = torch.autograd.grad(
                        attention_loss, (editor_input, weight), retain_graph=True
                    )
                    checks = {
                        "attention_rgb_grad_norm": attention_rgb.float().norm().item(),
                        "attention_final_grad_norm": attention_final.float()
                        .norm()
                        .item(),
                    }
                    if orthogonal:
                        (orthogonal_final,) = torch.autograd.grad(
                            edit_loss, weight, retain_graph=True
                        )
                        checks["orthogonal_final_grad_norm"] = (
                            orthogonal_final.float().norm().item()
                        )
                    if any(not math.isfinite(g) or g <= 0 for g in checks.values()):
                        raise RuntimeError("Invalid isolated edit loss gradients")
                    attention_metrics.update(checks)
                    del attention_rgb, attention_final
                del attention_loss, routing
            if not torch.isfinite(loss):
                raise RuntimeError(f"Rank {rank}: nonfinite loss at step {step}")
            loss.backward()
            # A single norm over the batch can hide a detached editor path.
            editor_grad = (
                condition.grad.float().flatten(1).norm(dim=1).amin().item()
                if condition.grad is not None
                else 0.0
            )
            rgb_grad = (
                editor_input.grad.float().flatten(1).norm(dim=1).amin().item()
                if editor_input.grad is not None
                else 0.0
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0, error_if_nonfinite=True
            ).item()
            if any(
                not math.isfinite(g) or g <= 0
                for g in (editor_grad, rgb_grad, grad_norm)
            ):
                raise RuntimeError(
                    f"Rank {rank}: missing or invalid gradients at step {step}"
                )
            before = model.network.final.weight.detach().clone()
            optimizer.step()
            update = (before - model.network.final.weight.detach()).abs().max().item()
            if not math.isfinite(update) or update <= 0:
                raise RuntimeError(
                    f"Rank {rank}: final layer did not update at step {step}"
                )
            torch.cuda.synchronize(device)
            metrics = {
                "step": step + step_offset,
                "source": sources[0] if batch_size == 1 else sources,
                "prompt": prompts[0] if batch_size == 1 else prompts,
                "loss": loss.item(),
                "edit_loss": edit_loss.item(),
                "fidelity_mae": fidelity_loss.item(),
                **latent_metrics,
                **attention_metrics,
                "max_delta_px": 255 * delta.max().item(),
                "editor_condition_grad_norm": editor_grad,
                "editor_rgb_grad_norm": rgb_grad,
                "diffvax_grad_norm": grad_norm,
                "max_final_weight_update": update,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
                "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
                "seconds": time.perf_counter() - start,
            }
            if rank_log is not None:
                print(json.dumps(metrics, allow_nan=False), file=rank_log, flush=True)
            del (
                prediction,
                condition,
                editor_input,
                loss,
                edit_loss,
                fidelity_loss,
                protected,
                delta,
            )
            now = time.monotonic()
            stop = (
                rank == 0
                and args.max_seconds is not None
                and now - started >= args.max_seconds
            )
            metrics, stop = aggregate_step(metrics, stop, device, rank, world_size)
            if rank == 0:
                metrics["examples_seen"] = (step + step_offset) * global_batch_size
                for name in totals:
                    totals[name] += metrics[name]
                peak_allocated = max(peak_allocated, metrics["peak_allocated_gib"])
                peak_reserved = max(peak_reserved, metrics["peak_reserved_gib"])
                line = json.dumps(metrics, allow_nan=False)
                print(line, file=log, flush=True)
                print(line, flush=True)
                if run is not None:
                    run.log(
                        {
                            "optimizer_step": metrics["step"],
                            "examples_seen": metrics["examples_seen"],
                            **{
                                f"train/{key}": value
                                for key, value in metrics.items()
                                if key
                                not in {"step", "source", "prompt", "examples_seen"}
                            },
                        }
                    )
                interval = args.checkpoint_every_seconds
                if (
                    not stop
                    and interval is not None
                    and now - last_checkpoint_time >= interval
                ):
                    save_weights(model, args.output_dir / "latest_diffvax.pth")
                    last_checkpoint_time = time.monotonic()
            if step % steps_per_epoch == 0:
                if rank == 0:
                    log_epoch(epoch_log, step, previews=preview_cases is not None)
                    totals = dict.fromkeys(epoch_keys, 0.0)
                if args.epoch_preview_samples and args.max_seconds is not None:
                    # Rank 0 may have reached the deadline while rendering.
                    if rank == 0:
                        stop = stop or time.monotonic() - started >= args.max_seconds
                    if world_size > 1:
                        flag = torch.tensor(int(stop), device=device)
                        dist.broadcast(flag, src=0)
                        stop = bool(flag.item())
            if stop:
                break
        if rank == 0 and step % steps_per_epoch:
            log_epoch(epoch_log, step)

    if rank != 0:
        return
    checkpoint = args.output_dir / "mask_free_diffvax.pth"
    save_weights(model, checkpoint)
    with torch.no_grad():
        preview = model.eval()(clean[:1])

    def save_rgb(image, name):
        pixels = (image[0] * 255).round().to(torch.uint8).cpu()
        to_pil_image(pixels).save(args.output_dir / name)

    save_rgb(clean, "source.png")
    save_rgb(preview, "protected.png")
    summary = {
        "checkpoint": str(checkpoint),
        "initial_checkpoint": str(initial_checkpoint),
        "cases": [row["id"] for row in used_rows] if args.cases else None,
        "source_hashes": (
            [row["source_sha256"] for row in used_rows] if args.cases else None
        ),
        "wandb_url": run.url if run is not None else None,
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "flux_model": args.flux_model,
        "flux_revision": revision,
        "gpu": torch.cuda.get_device_name(device),
        "text_device": args.text_device,
        "size": args.size,
        "steps": step,
        "requested_steps": args.steps,
        "step_offset": step_offset,
        "epoch_offset": args.epoch_offset,
        "cumulative_steps": step_offset + step,
        "cumulative_completed_epochs": args.epoch_offset + step // steps_per_epoch,
        "stop_reason": "wall_time" if stop else "steps",
        "elapsed_seconds": time.monotonic() - started,
        "denoise_steps": args.denoise_steps,
        "uncheckpointed_flux_blocks": args.uncheckpointed_flux_blocks,
        "rollout_sigmas": sigmas,
        "samples": len(used_rows),
        "world_size": world_size,
        "batch_size_per_gpu": batch_size,
        "global_batch_size": global_batch_size,
        "examples_seen": step * global_batch_size,
        "padding_per_epoch": padding_per_epoch,
        "steps_per_epoch": steps_per_epoch,
        "completed_epochs": step // steps_per_epoch,
        "epoch_preview_samples": args.epoch_preview_samples,
        "seed": args.seed,
        "epsilon_px": args.epsilon_px,
        "lr": args.lr,
        "fidelity_weight": args.fidelity_weight,
        "max_text_length": args.max_text_length,
        "edit_objective": args.edit_objective,
        "orthogonal_every_step": args.orthogonal_every_step,
        "paired_clean_edit_target": paired_edit,
        "subspace_artifact": str(args.subspace_artifact)
        if subspace_objective
        else None,
        "subspace_basis": args.subspace_basis,
        "subspace_rank": subspace_basis.shape[1] if subspace_objective else None,
        "latent_norm_weight": args.latent_norm_weight if norm_regularized else None,
        "neighbor_pairs": "neighbor_pairs.jsonl" if neighbor_objective else None,
        "attention_weight": args.attention_weight,
        "attention_uniform_weight": args.attention_uniform_weight,
        "attention_alpha": args.attention_alpha,
        "attention_warmup": args.attention_warmup,
        "attention_queries": args.attention_queries,
        "attention_blocks_per_step": args.attention_blocks_per_step,
        "objective": EDIT_OBJECTIVES[args.edit_objective]
        + (
            " + squared relative norm error to the clean source VAE latent"
            if norm_regularized and args.latent_norm_weight and not neighbor_objective
            else " + squared relative norm error to the neighbor VAE latent"
            if norm_regularized and args.latent_norm_weight and neighbor_objective
            else ""
        )
        + (" (averaged over post-Euler latents)" if args.orthogonal_every_step else "")
        + (
            " + sampled reference attention loss"
            if args.attention_weight and not attention_only
            else ""
        )
        + " + input RGB L1; no CFG, masks, or JPEG",
        "peak_allocated_gib": peak_allocated,
        "peak_reserved_gib": peak_reserved,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    if run is not None:
        run.summary["checkpoint_path"] = str(checkpoint)
        run.summary["peak_allocated_gib"] = summary["peak_allocated_gib"]
        run.summary["completed_epochs"] = summary["cumulative_completed_epochs"]
        publish_wandb_checkpoint(run, args.output_dir)
    print(f"Saved {checkpoint}", flush=True)


def main():
    started = time.monotonic()
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.cases:
        split, rows = load_cases(args.data_dir, args.cases)
    else:
        split, rows = sample_rows(args.data_dir, args.samples, args.seed)
    global_batch_size = world_size * args.batch_size
    if len(rows) < global_batch_size:
        raise SystemExit(
            f"Need at least {global_batch_size} training rows, got {len(rows)}"
        )
    if rank == 0:
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            raise SystemExit("--output-dir must be new or empty")
        args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported():
        raise SystemExit(f"Rank {rank} needs a BF16-capable CUDA GPU")
    if world_size > 1:
        dist.init_process_group("nccl")
    try:
        with ExitStack() as stack:
            run = None
            if rank == 0 and args.wandb:
                try:
                    import wandb
                except ImportError as exc:
                    raise SystemExit("Install the W&B extra to use --wandb") from exc
                config = {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()
                }
                config["training_cases"] = (
                    [row["id"] for row in rows] if args.cases else None
                )
                config["world_size"] = world_size
                run = stack.enter_context(
                    wandb.init(
                        project=args.wandb_project,
                        name=args.wandb_run_name,
                        config=None if args.wandb_resume_id else config,
                        id=args.wandb_resume_id,
                        resume="must" if args.wandb_resume_id else None,
                        dir=str(args.output_dir.resolve()),
                    )
                )
                if args.wandb_resume_id:
                    if not run.resumed:
                        raise RuntimeError("W&B did not resume the requested run")
                    run.summary[f"continuation_from_epoch_{args.epoch_offset}"] = {
                        "initial_weights": str(args.init_checkpoint),
                        "additional_updates": args.steps,
                        "optimizer_reset": True,
                    }
                    print(f"Resumed W&B run {run.id}", flush=True)
                print(f"W&B run: {run.url}", flush=True)
            train(args, split, rows, device, rank, world_size, started, run)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
