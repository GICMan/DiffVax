#!/usr/bin/env python3
"""Compare clean, initial, and trained protection with ordinary FLUX edits."""

import argparse
import json
import sys
import textwrap
from pathlib import Path

from evaluate_jpeg import fidelity, json_safe
from PIL import Image, ImageDraw, ImageFont, ImageOps
from train_mask_free import MODEL_ID, MODEL_REVISION, ROOT, load_cases


def save_grid(path, inputs, trials, case_id):
    tile, gutter, label_width = 224, 8, 122
    columns = list(inputs)
    rows = [("Editor input", "", inputs), *trials]
    width = label_width + len(columns) * (tile + gutter)
    height = 52 + len(rows) * (tile + 65)
    canvas = Image.new("RGB", (width, height), "#f4f6f8")
    draw = ImageDraw.Draw(canvas)
    normal = ImageFont.load_default(size=15)
    large = ImageFont.load_default(size=18)
    draw.text((8, 6), case_id, font=large, fill="black")
    for index, name in enumerate(columns):
        x = label_width + index * (tile + gutter)
        draw.text((x, 29), name.capitalize(), font=large, fill="black")
    for index, (label, prompt, images) in enumerate(rows):
        y = 48 + index * (tile + 65)
        draw.text((8, y + 55), label, font=normal, fill="black")
        if prompt:
            draw.multiline_text(
                (label_width, y),
                textwrap.fill(prompt, width=max(28, 30 * len(columns))),
                font=normal,
                fill="black",
            )
        for column, name in enumerate(columns):
            x = label_width + column * (tile + gutter)
            canvas.paste(images[name].resize((tile, tile)), (x, y + 54))
    canvas.save(path)


def save_png(image, path):
    part = path.with_suffix(".partial")
    image.save(part, format="PNG")
    part.replace(path)


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def evaluate_case(pipe, args, row, source, revision, models, training):
    import torch
    from torchvision.transforms.functional import pil_to_tensor, to_pil_image

    device = torch.device("cuda:0")
    directory = args.output_dir / row["id"]
    directory.mkdir(parents=True, exist_ok=True)
    prompts = {"training" if args.split == "train" else "manifest": row["edit_prompt"]}
    if "novel_prompt" in row:
        prompts["novel"] = row["novel_prompt"]
    settings = {
        "source_sha256": row["source_sha256"],
        "prompts": prompts,
        "model": args.flux_model,
        "revision": revision,
        "size": args.size,
        "steps": args.steps,
        "guidance": args.guidance,
    }
    settings_path = directory / "settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Incompatible cached FLUX settings in {directory}")
    else:
        settings_path.write_text(
            json.dumps(settings, indent=2) + "\n", encoding="utf-8"
        )

    clean = ImageOps.fit(source, (args.size, args.size), Image.Resampling.LANCZOS)
    inputs = {"clean": clean}
    if models:
        tensor = pil_to_tensor(clean).unsqueeze(0).to(device, torch.float32) / 255
        with torch.inference_mode():
            for name, model in models.items():
                pixels = (model(tensor)[0] * 255).round().to(torch.uint8).cpu()
                inputs[name] = to_pil_image(pixels)

    for name, image in inputs.items():
        save_png(image, directory / f"input_{name}.png")
    trials, records = [], []
    for role, prompt in prompts.items():
        for seed in args.seeds:
            images = {}
            for name, image in inputs.items():
                path = directory / f"{role}_{seed}_{name}.png"
                # Reuse only clean renders; checkpoint weights may have changed.
                if name == "clean" and path.exists():
                    images[name] = read_rgb(path)
                else:
                    images[name] = pipe(
                        image=image,
                        prompt=prompt,
                        width=args.size,
                        height=args.size,
                        num_inference_steps=args.steps,
                        guidance_scale=args.guidance,
                        generator=torch.Generator(device=device).manual_seed(seed),
                    ).images[0]
                    save_png(images[name], path)
                print(f"{row['id']}: {role}, seed {seed}, {name}", flush=True)
                records.append(
                    {
                        "case": row["id"],
                        "prompt_role": role,
                        "prompt": prompt,
                        "seed": seed,
                        "condition": name,
                        "file": path.name,
                        "instruction_succeeded": None,
                        "visibly_corrupted": None,
                    }
                )
            trials.append((f"{role.capitalize()}\nSeed {seed}", prompt, images))

    save_grid(
        directory / ("preflight.png" if args.clean_only else "comparison.png"),
        inputs,
        trials,
        row["id"],
    )
    if models:
        report = {
            name: fidelity(clean, image)
            for name, image in inputs.items()
            if name != "clean"
        }
        (directory / "fidelity.json").write_text(
            json.dumps(
                json_safe(
                    {
                        "training_dir": str(args.training_dir.resolve())
                        if args.training_dir
                        else None,
                        "arms": {name: str(path.resolve()) for name, path in args.arm},
                        "epsilon_px": training["epsilon_px"],
                        "input_fidelity": report,
                    }
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with (directory / "review_template.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                print(json.dumps(record), file=file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data/ultraedit_freeform"
    )
    parser.add_argument(
        "--cases", type=Path, default=ROOT / "configs/mask-free-overfit.json"
    )
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="train"
    )
    parser.add_argument(
        "--manifest-only", action="store_true", help="Skip novel prompts"
    )
    parser.add_argument("--case-id", help="Select a single case for parallel execution")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument(
        "--arm", nargs=2, action="append", default=[], metavar=("NAME", "TRAINING_DIR")
    )
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--flux-model", default=MODEL_ID)
    parser.add_argument("--flux-revision")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--guidance", type=float, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[5, 17])
    args = parser.parse_args()
    if sum(map(bool, (args.clean_only, args.training_dir, args.arm))) != 1:
        parser.error("Choose --clean-only, --training-dir, or one or more --arm pairs")
    names = [name for name, _ in args.arm]
    if len(names) != len(set(names)) or any(
        not name.replace("-", "").replace("_", "").isalnum()
        or name in {"clean", "initial"}
        for name in names
    ):
        parser.error("Arm names must be distinct and cannot be clean or initial")
    args.arm = [(name, Path(path)) for name, path in args.arm]
    if args.size < 32 or args.size % 16 or args.steps < 1:
        parser.error(
            "Size must be a multiple of 16 and at least 32; steps must be positive"
        )
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    split, cases = load_cases(
        args.data_dir, args.cases, args.split, require_novel=not args.manifest_only
    )
    if args.case_id:
        cases = [row for row in cases if row["id"] == args.case_id]
        if not cases:
            parser.error(f"Unknown case: {args.case_id}")

    import torch
    from diffusers import Flux2KleinPipeline

    sys.path.insert(0, str(ROOT / "src"))
    from diffvax.mask_free import MaskFreeDiffVax

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for FLUX evaluation")
    device = torch.device("cuda:0")
    revision = args.flux_revision or (
        MODEL_REVISION if args.flux_model == MODEL_ID else None
    )
    training, models = None, {}
    arms = args.arm or ([("trained", args.training_dir)] if args.training_dir else [])
    initial_weights = None
    for arm, directory in arms:
        settings = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        if (settings["flux_model"], settings["flux_revision"], settings["size"]) != (
            args.flux_model,
            revision,
            args.size,
        ):
            raise ValueError("Editor checkpoint and input size must match training")
        initial = torch.load(
            directory / "initial_diffvax.pth", map_location="cpu", weights_only=True
        )
        if training is None:
            training = settings
            initial_weights = initial
            model = MaskFreeDiffVax(training["epsilon_px"])
            model.network.load_state_dict(initial_weights)
            models["initial"] = model.to(device).eval()
        elif (
            training["epsilon_px"] != settings["epsilon_px"]
            or initial.keys() != initial_weights.keys()
            or not all(
                torch.equal(tensor, initial_weights[key])
                for key, tensor in initial.items()
            )
        ):
            raise ValueError(
                "All evaluation arms must share an initialization and epsilon"
            )
        model = MaskFreeDiffVax(settings["epsilon_px"])
        model.network.load_state_dict(
            torch.load(
                directory / "mask_free_diffvax.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        models[arm] = model.to(device).eval()

    pipe = Flux2KleinPipeline.from_pretrained(
        args.flux_model, revision=revision, dtype=torch.bfloat16
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    for row in cases:
        evaluate_case(
            pipe,
            args,
            row,
            read_rgb(split / row["file_name"]),
            revision,
            models,
            training,
        )


if __name__ == "__main__":
    main()
