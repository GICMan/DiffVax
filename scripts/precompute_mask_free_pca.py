#!/usr/bin/env python3
"""Collect clean four-step FLUX latents in shards, then fit paired PCA/random bases."""

import argparse
import json
import sys
from pathlib import Path

import torch
from train_mask_free import ROOT, load_cases, sample_rows


def collect(args):
    from diffusers import Flux2KleinPipeline
    from PIL import Image, ImageOps
    from torchvision.transforms.functional import pil_to_tensor

    sys.path.insert(0, str(ROOT / "src"))
    from diffvax.mask_free import FluxRollout

    split, rows = sample_rows(
        args.data_dir, args.samples, args.seed, unique_sources=True
    )
    if args.exclude_cases:
        _, excluded = load_cases(args.data_dir, args.exclude_cases)
        hashes = {row["source_sha256"] for row in excluded}
        rows = [row for row in rows if row["source_sha256"] not in hashes]
    validation, val_rows = sample_rows(
        args.data_dir,
        args.validation_samples,
        args.seed,
        "validation",
        unique_sources=True,
    )
    tagged = [("train", split, row) for row in rows] + [
        ("validation", validation, row) for row in val_rows
    ]
    settings = {
        key: getattr(args, key)
        for key in ("flux_model", "flux_revision", "size", "max_text_length", "seed")
    }
    settings["denoise_steps"] = 4
    device = torch.device("cuda:0")
    pipe = Flux2KleinPipeline.from_pretrained(
        args.flux_model, revision=args.flux_revision, dtype=torch.bfloat16
    ).to(device)
    for module in (pipe.transformer, pipe.vae, pipe.text_encoder):
        module.eval().requires_grad_(False)
    editor = FluxRollout(pipe, device, device, args.max_text_length, steps=4)
    records, latents = [], []
    with torch.no_grad():
        for i in range(args.shard, len(tagged), args.shards):
            name, directory, row = tagged[i]
            noise_seed = args.seed + i
            with Image.open(directory / row["file_name"]) as image:
                rgb = ImageOps.fit(
                    image.convert("RGB"),
                    (args.size, args.size),
                    Image.Resampling.LANCZOS,
                )
                rgb = pil_to_tensor(rgb)[None].to(device, torch.float32) / 255
            text = editor.encode_prompt([row["edit_prompt"]])
            z, _ = editor.predict(
                rgb, text, torch.Generator(device=device).manual_seed(noise_seed)
            )
            latents.append(z.flatten().cpu())
            records.append(dict(row, split=name, index=i, noise_seed=noise_seed))
            print(f"{len(records)}: {name} {i}", flush=True)
    torch.save(
        dict(settings=settings, records=records, latents=torch.stack(latents)),
        args.output,
    )


def fit(args):
    parts = [torch.load(p, weights_only=True, map_location="cpu") for p in args.parts]
    settings = parts[0]["settings"]
    if any(part["settings"] != settings for part in parts):
        raise ValueError("Inconsistent shard settings")
    rows = sorted(
        (record["index"], record, latent)
        for part in parts
        for record, latent in zip(part["records"], part["latents"], strict=True)
    )
    if [index for index, _, _ in rows] != list(range(len(rows))):
        raise ValueError("Missing or duplicate latent indices")
    train = torch.stack([z for _, row, z in rows if row["split"] == "train"])
    val = torch.stack([z for _, row, z in rows if row["split"] == "validation"])
    if not 0 < args.rank < min(train.shape) or not all(
        torch.isfinite(x).all() for x in (train, val)
    ):
        raise ValueError("Invalid rank or nonfinite latents")
    mean = train.mean(dim=0)
    x = train - mean
    # Diagonalize the small sample Gram matrix, then recover right singular vectors.
    eigenvalues, vectors = torch.linalg.eigh(x @ x.T)
    if eigenvalues[-args.rank] <= 0:
        raise ValueError("Insufficient nonzero PCA directions")
    pca = torch.linalg.qr(x.T @ vectors[:, -args.rank :].flip(1)).Q.contiguous()
    generator = torch.Generator().manual_seed(args.random_seed)
    random = torch.linalg.qr(torch.randn(pca.shape, generator=generator)).Q.contiguous()
    bases = {"pca": pca, "random": random}
    torch.save(dict(settings=settings, mean=mean, bases=bases), args.output)
    stats = dict(
        settings=settings,
        rank=args.rank,
        random_seed=args.random_seed,
        train=len(train),
        validation=len(val),
    )
    for split, data in (("train", x), ("validation", val - mean)):
        stats[split + "_mean_energy_fraction"] = {
            name: ((data @ basis).square().sum(1) / data.square().sum(1)).mean().item()
            for name, basis in bases.items()
        }
    stats["train_explained_variance"] = (
        eigenvalues[-args.rank :].sum() / eigenvalues.sum()
    ).item()
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    args.output.with_suffix(".rows.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for _, row, _ in rows)
    )
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    gather = commands.add_parser("collect")
    gather.set_defaults(run=collect)
    gather.add_argument(
        "--data-dir", type=Path, default=ROOT / "data/ultraedit_freeform"
    )
    gather.add_argument("--flux-model", required=True)
    gather.add_argument("--flux-revision", required=True)
    gather.add_argument("--size", type=int, default=512)
    gather.add_argument("--max-text-length", type=int, default=128)
    gather.add_argument("--samples", type=int, default=256)
    gather.add_argument("--validation-samples", type=int, default=32)
    gather.add_argument("--exclude-cases", type=Path)
    gather.add_argument("--seed", type=int, default=101)
    gather.add_argument("--shard", type=int, default=0)
    gather.add_argument("--shards", type=int, default=1)
    solve = commands.add_parser("fit")
    solve.set_defaults(run=fit)
    solve.add_argument("parts", nargs="+", type=Path)
    solve.add_argument("--rank", type=int, default=32)
    solve.add_argument("--random-seed", type=int, default=23)
    for command in (gather, solve):
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
