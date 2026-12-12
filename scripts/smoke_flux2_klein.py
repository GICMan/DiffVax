#!/usr/bin/env python3
"""Run one mask-free FLUX.2 klein 4B base edit and record GPU usage."""

import argparse
import json
import time
from pathlib import Path

from PIL import Image, ImageOps

MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_ID, help="Hub ID or local model path")
    parser.add_argument("--revision", help="Optional Hub revision for --model")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--guidance", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()
    if args.size < 16 or args.size % 16 or args.steps < 1:
        parser.error("--size must be a positive multiple of 16 and --steps positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("--output-dir must be new or empty")

    import torch
    from diffusers import Flux2KleinPipeline

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this smoke test")
    with Image.open(args.image) as image:
        source = ImageOps.fit(
            ImageOps.exif_transpose(image).convert("RGB"),
            (args.size, args.size),
            Image.Resampling.LANCZOS,
        )

    revision = args.revision or (REVISION if args.model == MODEL_ID else None)
    device = torch.device("cuda:0")
    # Initialize the CUDA allocator before resetting its counters.
    torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model, revision=revision, torch_dtype=torch.bfloat16
    )
    if args.cpu_offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - start
    load_peak = torch.cuda.max_memory_allocated(device)

    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    edited = pipe(
        image=source,
        prompt=args.prompt,
        width=args.size,
        height=args.size,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).images[0]
    torch.cuda.synchronize(device)
    edit_seconds = time.perf_counter() - start
    if edited.size != source.size or all(lo == hi for lo, hi in edited.getextrema()):
        raise RuntimeError("Editor returned an unexpected size or a uniform image")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    source.save(args.output_dir / "input.png")
    edited.save(args.output_dir / "edited.png")
    comparison = Image.new("RGB", (2 * source.width, source.height))
    comparison.paste(source, (0, 0))
    comparison.paste(edited, (source.width, 0))
    comparison.save(args.output_dir / "comparison.png")
    summary = {
        "model": args.model,
        "revision": revision,
        "gpu": torch.cuda.get_device_name(device),
        "dtype": "bfloat16",
        "cpu_offload": args.cpu_offload,
        "input": str(args.image),
        "prompt": args.prompt,
        "size": list(edited.size),
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
        "load_seconds": load_seconds,
        "edit_seconds": edit_seconds,
        "load_peak_allocated_gib": load_peak / 1024**3,
        "edit_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "edit_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
    }
    report = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
