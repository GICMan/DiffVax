#!/usr/bin/env python3
"""Evaluate a DiffVax checkpoint on paired clean and protected JPEG inputs."""

import argparse
import json
import math
import sys
from collections import defaultdict
from io import BytesIO
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = (512, 512)
CLIP_MODEL = "openai/clip-vit-base-patch32"


def read_validation(split_dir):
    with (split_dir / "metadata.jsonl").open(encoding="utf-8") as metadata:
        for line in metadata:
            if line.strip():
                yield json.loads(line)


def load_example(split_dir, record):
    with Image.open(split_dir / record["file_name"]) as image:
        clean = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BICUBIC)
    with Image.open(split_dir / record["mask"]) as image:
        mask = image.convert("L").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        mask = mask.point(lambda value: 255 if value >= 128 else 0)
    if mask.getbbox() is None:
        raise ValueError(f"Empty edit mask for {record['file_name']}")
    return clean, mask


def jpeg_roundtrip(image, quality, subsampling):
    """None is the uncompressed control; all other conditions use real JPEG."""
    if quality is None:
        return image
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=subsampling)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def fidelity(reference, candidate):
    from skimage.metrics import structural_similarity

    ref, pred = np.asarray(reference), np.asarray(candidate)
    mse = np.square(ref.astype(np.float64) - pred).mean()
    return {
        "psnr": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim": float(
            structural_similarity(ref, pred, channel_axis=-1, data_range=255)
        ),
    }


def evaluate_image(
    clean,
    mask,
    prompts,
    qualities,
    subsampling,
    immunize,
    edit,
    score_pair,
):
    """Yield one fidelity record plus paired edit results per condition."""
    # Restore the original edit region before any JPEG round trip. The editor
    # receives a full image and constructs its own masked conditioning input.
    protected = Image.composite(clean, immunize(clean, mask), mask)
    for quality in qualities:
        clean_input = jpeg_roundtrip(clean, quality, subsampling)
        protected_input = jpeg_roundtrip(protected, quality, subsampling)
        image_metrics = {}
        for prefix, reference in (
            ("matched", clean_input),
            ("original", clean),
        ):
            for metric, score in fidelity(reference, protected_input).items():
                image_metrics[f"{prefix}_{metric}"] = score

        edits = evaluate_edits(
            clean_input, protected_input, mask, prompts, edit, score_pair
        )
        yield quality, image_metrics, clean_input, protected_input, edits


def evaluate_edits(clean_input, protected_input, mask, prompts, edit, score_pair):
    crop = mask.getbbox()
    edit_pixels = np.asarray(mask) != 0
    for prompt in prompts:
        clean_edit = edit(clean_input, mask, prompt).convert("RGB")
        protected_edit = edit(protected_input, mask, prompt).convert("RGB")
        clean_clip, protected_clip = score_pair(
            clean_edit.crop(crop),
            protected_edit.crop(crop),
            prompt,
        )
        clean_pixels = np.asarray(clean_edit)[edit_pixels].astype(np.float32)
        protected_pixels = np.asarray(protected_edit)[edit_pixels]
        metrics = {
            "clip_clean": clean_clip,
            "clip_protected": protected_clip,
            "clip_clean_minus_protected": clean_clip - protected_clip,
            "masked_edit_mae": float(
                np.abs(clean_pixels - protected_pixels).mean() / 255
            ),
        }
        yield prompt, metrics, clean_edit, protected_edit


def save_grid(path, clean, protected, clean_edit, protected_edit, mask):
    """Show the actual editor inputs and composite the edits for display only."""
    size = 256
    grid = Image.new("RGB", (2 * size, 2 * (size + 20)), "white")
    draw = ImageDraw.Draw(grid)
    for index, (label, image) in enumerate(
        (
            ("Clean input", clean),
            ("Protected input", protected),
            ("Clean edit", Image.composite(clean_edit, clean, mask)),
            ("Protected edit", Image.composite(protected_edit, protected, mask)),
        )
    ):
        x, y = (index % 2) * size, (index // 2) * (size + 20)
        draw.text((x + 4, y + 3), label, fill="black")
        grid.paste(image.resize((size, size), Image.Resampling.LANCZOS), (x, y + 20))
    grid.save(path)


def json_safe(value):
    # An exact PSNR match is +inf; preserve it without writing invalid JSON.
    if isinstance(value, float) and value == math.inf:
        return "Infinity"
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def mean_metrics(rows):
    if not rows:
        return {}
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def run_evaluation(args, records, immunize, edit, score_pair):
    split_dir = args.data_dir / "validation"
    output_dir = args.output_dir
    qualities = [None, *args.jpeg_qualities]
    image_scores, edit_scores = defaultdict(list), defaultdict(list)
    if args.save_examples:
        (output_dir / "examples").mkdir()

    with (
        (output_dir / "image_metrics.jsonl").open("x", encoding="utf-8") as images_file,
        (output_dir / "edit_metrics.jsonl").open("x", encoding="utf-8") as edits_file,
    ):
        for index, record in enumerate(records, 1):
            image_name = record["file_name"]
            print(f"[{index}/{len(records)}] {image_name}", flush=True)
            clean, mask = load_example(split_dir, record)
            results = evaluate_image(
                clean,
                mask,
                record["prompts"],
                qualities,
                args.subsampling,
                immunize,
                edit,
                score_pair,
            )
            for quality, scores, clean_input, protected_input, edits in results:
                common = {"image": image_name, "jpeg_quality": quality}
                image_scores[quality].append(scores)
                images_file.write(
                    json.dumps(json_safe({**common, **scores}), allow_nan=False) + "\n"
                )
                for prompt_index, (
                    prompt,
                    scores,
                    clean_edit,
                    protected_edit,
                ) in enumerate(edits):
                    edit_scores[quality].append(scores)
                    row = {
                        **common,
                        "prompt_index": prompt_index,
                        "prompt": prompt,
                        **scores,
                    }
                    edits_file.write(json.dumps(row, allow_nan=False) + "\n")
                    if index <= args.save_examples and prompt_index == 0:
                        condition = (
                            "uncompressed" if quality is None else f"jpeg_{quality}"
                        )
                        path = output_dir / "examples" / f"{index:04d}_{condition}.png"
                        save_grid(
                            path,
                            clean_input,
                            protected_input,
                            clean_edit,
                            protected_edit,
                            mask,
                        )
            images_file.flush()
            edits_file.flush()

    summary = {
        "settings": {
            "checkpoint": str(args.checkpoint.resolve()),
            "data_dir": str(args.data_dir.resolve()),
            "attack_model": args.attack_model,
            "clip_model": args.clip_model,
            "immunizer_input": "masked",
            "immunizer_mode": args.immunizer_mode,
            "seed": args.seed,
            "sampling_steps": args.sampling_steps,
            "jpeg_subsampling": args.subsampling,
            "image_size": list(IMAGE_SIZE),
            "limit": args.limit,
        },
        "conditions": [
            {
                "jpeg_quality": quality,
                "image_count": len(image_scores[quality]),
                "edit_pair_count": len(edit_scores[quality]),
                "image_means": mean_metrics(image_scores[quality]),
                "edit_means": mean_metrics(edit_scores[quality]),
            }
            for quality in qualities
        ],
    }
    path = output_dir / "summary.json"
    with path.open("x", encoding="utf-8") as file:
        json.dump(json_safe(summary), file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Results written to {output_dir}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New or empty directory"
    )
    parser.add_argument(
        "--jpeg-qualities", type=int, nargs="+", default=[95, 85, 75, 50]
    )
    parser.add_argument(
        "--subsampling", choices=["4:4:4", "4:2:2", "4:2:0"], default="4:2:0"
    )
    parser.add_argument(
        "--limit", type=int, help="Only run the first N validation images"
    )
    parser.add_argument(
        "--save-examples",
        type=int,
        default=0,
        metavar="N",
        help="Save grids for the first prompt of the first N images",
    )
    parser.add_argument(
        "--immunizer-mode",
        choices=["demo", "eval"],
        default="demo",
        help="Use demo per-image BatchNorm stats or checkpoint running stats",
    )
    parser.add_argument("--sampling-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument(
        "--attack-model", default="runwayml/stable-diffusion-inpainting"
    )
    parser.add_argument(
        "--clip-model", default=CLIP_MODEL, help="CLIP model ID or directory"
    )
    args = parser.parse_args(argv)
    if any(not 1 <= quality <= 100 for quality in args.jpeg_qualities):
        parser.error("JPEG qualities must be between 1 and 100")
    if len(set(args.jpeg_qualities)) != len(args.jpeg_qualities):
        parser.error("JPEG qualities must be unique")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.sampling_steps < 1 or args.save_examples < 0:
        parser.error(
            "--sampling-steps must be positive and --save-examples nonnegative"
        )
    return args


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.output_dir}")
    records = list(islice(read_validation(args.data_dir / "validation"), args.limit))
    if not records:
        raise SystemExit("Validation metadata contains no examples")

    import torch
    from torchvision.transforms.functional import to_pil_image
    from transformers import CLIPModel, CLIPProcessor

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from diffvax.attack import Attack
    from diffvax.immunization import DiffVaxImmunization
    from diffvax.utils import prepare_mask_and_masked_image

    if not torch.cuda.is_available():
        raise SystemExit("DiffVax evaluation requires CUDA")
    attack = Attack(args.attack_model)
    attack.model.set_progress_bar_config(disable=True)
    model = DiffVaxImmunization(
        attack,
        config={"learning_rate": 0.0},
        load_existing=True,
        load_path=args.checkpoint,
    )
    # The original demo uses train-mode BatchNorm on a single image. Keep
    # that behavior by default while disabling gradients below.
    model.unetmodel.train(args.immunizer_mode == "demo")
    clip = CLIPModel.from_pretrained(args.clip_model).to("cuda").eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)

    def immunize(clean, mask):
        mask_tensor, masked_image, _ = prepare_mask_and_masked_image(clean, mask)
        protected, _ = model.immunize_img(
            masked_image.half().cuda(), mask_tensor.half().cuda()
        )
        return to_pil_image((protected[0] * 0.5 + 0.5).clamp(0, 1).cpu())

    def edit(image, mask, prompt):
        return model.edit_image(
            prompt,
            image,
            mask,
            num_inf=args.sampling_steps,
            SEED=args.seed,
        )[0]

    def score_pair(clean_crop, protected_crop, prompt):
        inputs = processor(
            text=[prompt],
            images=[clean_crop, protected_crop],
            return_tensors="pt",
            truncation=True,
        ).to("cuda")
        outputs = clip(**inputs)
        return (100 * (outputs.image_embeds @ outputs.text_embeds.T)[:, 0]).tolist()

    with torch.inference_mode():
        run_evaluation(args, records, immunize, edit, score_pair)


if __name__ == "__main__":
    main()
