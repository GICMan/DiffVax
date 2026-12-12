#!/usr/bin/env python3
"""Export separate PNGs for explicitly selected cases from the Pico paper run."""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

if __package__:
    from .benchmark_pico_banana_fidelity import ROOT, read_source, sha256
    from .evaluate_jpeg import fidelity
else:
    from benchmark_pico_banana_fidelity import ROOT, read_source, sha256
    from evaluate_jpeg import fidelity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be between zero and --shards minus one")

    with args.selection.open() as file:
        selection = list(csv.DictReader(file))[args.shard :: args.shards]
    with (args.benchmark_dir / "per_sample.csv").open() as file:
        scores = {int(row["index"]): row for row in csv.DictReader(file)}
    config = json.loads((args.benchmark_dir / "config.json").read_text())
    manifest = Path(config["manifest"])
    if sha256(manifest) != config["manifest_sha256"]:
        raise ValueError("Validation manifest hash mismatch")
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    checkpoint = Path(config["checkpoint"])
    if sha256(checkpoint) != config["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")

    import torch
    from diffusers import Flux2KleinPipeline

    sys.path.insert(0, str(ROOT / "src"))
    from diffvax.mask_free import MaskFreeDiffVax

    device = torch.device("cuda:0")
    size = config["size"]
    models = None
    for selection_row in selection:
        index = int(selection_row["index"])
        row = rows[index]
        score = scores[index]
        if score["source_sha256"] != row["source_sha256"]:
            raise ValueError(f"Benchmark/manifest mismatch for sample {index}")
        folder = args.output_dir / selection_row["group"] / f"{index:04d}"
        folder.mkdir(parents=True, exist_ok=False)
        cached = args.benchmark_dir / "examples" / f"{index:04d}"
        if cached.exists():
            for filename in (
                "clean.png",
                "protected.png",
                "clean_edit.png",
                "protected_edit.png",
            ):
                shutil.copyfile(cached / filename, folder / filename)
        else:
            if models is None:
                immunizer = MaskFreeDiffVax(config["epsilon_px"])
                immunizer.network.load_state_dict(
                    torch.load(checkpoint, map_location="cpu", weights_only=True)
                )
                immunizer.to(device).eval()
                pipe = Flux2KleinPipeline.from_pretrained(
                    config["editor"], dtype=torch.bfloat16, local_files_only=True
                ).to(device)
                pipe.set_progress_bar_config(disable=True)
                models = immunizer, pipe
            clean = read_source(manifest.parent / row["file_name"], row, size)
            tensor = torch.from_numpy(clean).permute(2, 0, 1)[None].contiguous()
            tensor = tensor.to(device, torch.float32) / 255
            with torch.inference_mode():
                pixels = (immunizer(tensor)[0] * 255).round().byte()
                protected = pixels.permute(1, 2, 0).cpu().numpy()
                images = [Image.fromarray(pixels) for pixels in (clean, protected)]
                edits = [
                    pipe(
                        image=image,
                        prompt=row["edit_prompt"],
                        width=size,
                        height=size,
                        num_inference_steps=config["steps"],
                        guidance_scale=config["guidance"],
                        generator=torch.Generator(device=device).manual_seed(
                            config["seed"]
                        ),
                    ).images[0]
                    for image in images
                ]
            for prefix, image, edit in zip(
                ("clean", "protected"), images, edits, strict=True
            ):
                image.save(folder / f"{prefix}.png")
                edit.save(folder / f"{prefix}_edit.png")
        with (
            Image.open(folder / "clean_edit.png") as clean_edit,
            Image.open(folder / "protected_edit.png") as protected_edit,
        ):
            exported_edit_scores = fidelity(clean_edit, protected_edit)
        with (
            Image.open(folder / "clean.png") as original,
            Image.open(folder / "protected.png") as protected_input,
        ):
            exported_noise_ssim = fidelity(original, protected_input)["ssim"]
        payload = {
            "selection": selection_row,
            "source": row,
            "benchmark_metrics": score,
            "exported_images": {
                "from_benchmark_cache": cached.exists(),
                "edit_scores": exported_edit_scores,
                "noise_ssim": exported_noise_ssim,
            },
        }
        (folder / "prompt.txt").write_text(row["edit_prompt"] + "\n")
        (folder / "details.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Exported {folder}", flush=True)


if __name__ == "__main__":
    main()
