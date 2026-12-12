#!/usr/bin/env python3
"""Adapt DiffVax Table 1 to paired mask-free FLUX edits on held-out Pico-Banana."""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

if __package__:
    from .benchmark_pico_banana_fidelity import (
        ROOT,
        describe,
        load_validation,
        read_source,
        sha256,
    )
    from .evaluate_jpeg import fidelity
else:
    from benchmark_pico_banana_fidelity import (
        ROOT,
        describe,
        load_validation,
        read_source,
        sha256,
    )
    from evaluate_jpeg import fidelity

MEASURES = (
    "edit_ssim",
    "edit_psnr",
    "edit_fsim",
    "noise_ssim",
    "protected_clip_t",
    "clean_clip_t",
    "clip_t_drop",
    "immunize_seconds",
    "immunize_peak_allocated_mib",
    "immunize_peak_reserved_mib",
)


def summarize(output, rows, config):
    by_index = {}
    for part in sorted(output.glob("shard-*.jsonl")):
        with part.open() as file:
            for line in file:
                record = json.loads(line)
                index = record["index"]
                if (
                    index in by_index
                    or not 0 <= index < len(rows)
                    or record["source_sha256"] != rows[index]["source_sha256"]
                ):
                    raise ValueError(f"Invalid or duplicate result in {part}: {index}")
                by_index[index] = record
    if not by_index:
        raise ValueError("No samples have been scored")
    results = [by_index[index] for index in sorted(by_index)]
    summary = {
        **config,
        "scored": len(results),
        "complete": len(results) == len(rows),
        "metrics": {key: describe(results, key) for key in MEASURES},
    }
    with (output / "per_sample.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Scored {len(results)}/{len(rows)} validation images")


def run_shard(args, rows, config):
    import cv2
    import open_clip
    import torch
    from diffusers import Flux2KleinPipeline
    from torch.nn.functional import normalize

    sys.path.insert(0, str(ROOT / "src"))
    from diffvax.mask_free import MaskFreeDiffVax
    from diffvax.metrics.fsim import calculate_fsim

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device = torch.device("cuda:0")
    size = config["size"]
    part = args.output_dir / f"shard-{args.shard:02d}.jsonl"
    indices = list(range(args.shard, len(rows), args.shards))
    if part.exists():
        done = {json.loads(line)["index"] for line in part.read_text().splitlines()}
        indices = [index for index in indices if index not in done]
    if not indices:
        return

    immunizer = MaskFreeDiffVax(config["epsilon_px"])
    immunizer.network.load_state_dict(
        torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    )
    immunizer.to(device).eval()
    with torch.inference_mode():
        warmup = torch.zeros((1, 3, size, size), device=device)
        for _ in range(5):
            immunizer(warmup)
        del warmup
        torch.cuda.synchronize()
        prepared = []
        for index in indices:
            row = rows[index]
            clean = read_source(
                args.data_dir / "validation" / row["file_name"], row, size
            )
            tensor = torch.from_numpy(clean).permute(2, 0, 1)[None].contiguous()
            tensor = tensor.to(device, torch.float32) / 255
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            pixels = immunizer(tensor)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            allocated = torch.cuda.max_memory_allocated() / 2**20
            reserved = torch.cuda.max_memory_reserved() / 2**20
            protected = (pixels[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy()
            del tensor, pixels
            prepared.append((index, clean, protected, elapsed, allocated, reserved))
    del immunizer
    torch.cuda.empty_cache()

    clip, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=str(args.clip_weights), device=device
    )
    clip.eval()
    tokenize = open_clip.get_tokenizer("ViT-B-32")
    pipe = Flux2KleinPipeline.from_pretrained(
        config["editor"], dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    with torch.inference_mode(), part.open("a", encoding="utf-8", buffering=1) as file:
        for index, clean, protected, elapsed, allocated, reserved in prepared:
            row = rows[index]
            prompt = row["edit_prompt"]
            start_edit = perf_counter()
            edits = [
                pipe(
                    image=Image.fromarray(pixels),
                    prompt=prompt,
                    width=size,
                    height=size,
                    num_inference_steps=config["steps"],
                    guidance_scale=config["guidance"],
                    generator=torch.Generator(device=device).manual_seed(
                        config["seed"]
                    ),
                ).images[0]
                for pixels in (clean, protected)
            ]
            images = torch.stack([preprocess(image) for image in edits]).to(device)
            image_features = normalize(clip.encode_image(images).float())
            text_features = normalize(
                clip.encode_text(tokenize([prompt]).to(device)).float()
            )
            clean_clip, protected_clip = (
                (100 * image_features @ text_features.T).flatten().tolist()
            )
            ref, pred = map(np.asarray, edits)
            edit_scores = fidelity(ref, pred)
            record = {
                "index": index,
                "open_images_id": row["open_images_id"],
                "source_sha256": row["source_sha256"],
                "file_name": row["file_name"],
                "edit_type": row["edit_type"],
                "edit_ssim": edit_scores["ssim"],
                "edit_psnr": edit_scores["psnr"],
                "edit_fsim": float(calculate_fsim(ref, pred)),
                "noise_ssim": fidelity(clean, protected)["ssim"],
                "protected_clip_t": protected_clip,
                "clean_clip_t": clean_clip,
                "clip_t_drop": clean_clip - protected_clip,
                "immunize_seconds": elapsed,
                "immunize_peak_allocated_mib": allocated,
                "immunize_peak_reserved_mib": reserved,
            }
            file.write(json.dumps(record) + "\n")
            if index < args.shards:
                preview = args.output_dir / "examples" / f"{index:04d}"
                preview.mkdir(parents=True, exist_ok=True)
                Image.fromarray(clean).save(preview / "clean.png")
                Image.fromarray(protected).save(preview / "protected.png")
                edits[0].save(preview / "clean_edit.png")
                edits[1].save(preview / "protected_edit.png")
                (preview / "prompt.txt").write_text(prompt + "\n")
            print(
                f"Sample {index}: {perf_counter() - start_edit:.2f}s (edits + metrics)",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "training-dir", "output-dir", "clip-weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--shards", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard", type=int)
    mode.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if min(args.steps, args.shards, args.count) < 1 or (
        args.shard is not None and not 0 <= args.shard < args.shards
    ):
        parser.error("Invalid count, steps, or shard index")
    manifests = [args.training_dir / "training_rows.jsonl", *args.exclude_manifest]
    manifest, rows = load_validation(args.data_dir, manifests, args.count)
    settings = json.loads((args.training_dir / "summary.json").read_text())
    checkpoint = args.training_dir / "mask_free_diffvax.pth"
    config = {
        "paper": "https://arxiv.org/abs/2411.17957 (Table 1)",
        "dataset": "Pico-Banana-400K single-turn SFT (held-out validation)",
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "excluded_manifests": {str(path.resolve()): sha256(path) for path in manifests},
        "expected": len(rows),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint),
        "size": settings["size"],
        "epsilon_px": settings["epsilon_px"],
        "editor": settings["flux_model"],
        "editor_revision": settings["flux_revision"],
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "shards": args.shards,
        "clip": "OpenCLIP ViT-B-32 laion2b_s34b_b79k; 100 × cosine",
        "clip_weights": str(args.clip_weights.resolve()),
        "protocol": (
            "One dataset instruction per source. Paired clean/protected FLUX edits, "
            "same prompt and noise seed. Full-frame RGB metrics; no masks or JPEG. "
            "Immunizer-only, warm, synchronized GPU latency; excludes I/O."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "config.json"
    if args.summarize:
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Incompatible benchmark configuration")
        summarize(args.output_dir, rows, config)
    else:
        temporary = args.output_dir / f"config-{args.shard:02d}.tmp"
        temporary.write_text(json.dumps(config, indent=2) + "\n")
        try:
            config_path.hardlink_to(temporary)
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Incompatible benchmark configuration")
        run_shard(args, rows, config)


if __name__ == "__main__":
    main()
