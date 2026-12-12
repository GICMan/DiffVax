#!/usr/bin/env python3
"""Evaluate saved attention-overfit arms with short probes and standard FLUX edits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_jpeg import fidelity
from evaluate_mask_free import read_rgb, save_grid
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from train_mask_free import ROOT, load_cases

from diffvax.mask_free import FluxRollout, MaskFreeDiffVax
from diffvax.mask_free_attention import BLOCKS, RoutingProbe


def configure(args):
    if args.single_training:
        path = args.single_training
        return {"trained": path}, json.loads((path / "summary.json").read_text())
    arms = dict(zip(("orthogonal", "mass", "uniform"), args.training, strict=True))
    summaries = {
        name: json.loads((path / "summary.json").read_text())
        for name, path in arms.items()
    }
    first = summaries["orthogonal"]
    for key in (
        "flux_model",
        "flux_revision",
        "epsilon_px",
        "size",
        "seed",
        "steps",
        "init_checkpoint",
        "cases",
        "denoise_steps",
        "max_text_length",
    ):
        if any(summary[key] != first[key] for summary in summaries.values()):
            raise ValueError(f"Training mismatch: {key}")
    return arms, first


def load_model(summary, path, device):
    model = MaskFreeDiffVax(summary["epsilon_px"])
    model.network.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    return model.to(device).eval()


def saved_control(directory, settings, name):
    if directory is None:
        return None
    candidate = directory / name
    if not candidate.is_file():
        return None
    if json.loads((directory / "settings.json").read_text()) != settings:
        raise ValueError(f"Mismatched cached control {directory}")
    return read_rgb(candidate)


@torch.inference_mode()
def evaluate(args):
    from diffusers import Flux2KleinPipeline

    arms, summary = configure(args)
    split, cases = load_cases(
        args.data_dir, args.cases, args.split, require_novel=args.split == "train"
    )
    cases = [row for row in cases if not args.case_id or row["id"] == args.case_id]
    if not cases:
        raise ValueError("No cases selected")
    device = torch.device("cuda:0")
    size = summary["size"]
    first, *others = arms.values()
    initial = first / "initial_diffvax.pth"
    if others and any(
        (path / initial.name).read_bytes() != initial.read_bytes() for path in others
    ):
        raise ValueError("Arms do not share byte-identical initial immunizer weights")
    models = {
        name: load_model(summary, path, device)
        for name, path in {
            "initial": initial,
            **{name: folder / "mask_free_diffvax.pth" for name, folder in arms.items()},
        }.items()
    }
    pipe = Flux2KleinPipeline.from_pretrained(
        summary["flux_model"], revision=summary["flux_revision"], dtype=torch.bfloat16
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    editor = FluxRollout(
        pipe, device, device, summary["max_text_length"], summary["denoise_steps"]
    )

    def seed_generator(seed):
        return torch.Generator(device=device).manual_seed(seed)

    for row in cases:
        case = row["id"]
        base = args.output / case
        base.mkdir(parents=True, exist_ok=False)
        print(f"{case}: building inputs", flush=True)
        cache = args.controls / case if args.controls else None
        prompts = {
            "training" if args.split == "train" else "manifest": row["edit_prompt"]
        }
        if args.split == "train":
            prompts["novel"] = row["novel_prompt"]
        settings = {
            "source_sha256": row["source_sha256"],
            "prompts": prompts,
            "model": summary["flux_model"],
            "revision": summary["flux_revision"],
            "size": size,
            "steps": 24,
            "guidance": 4,
        }
        (base / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        clean = ImageOps.fit(
            read_rgb(split / row["file_name"]), (size, size), Image.Resampling.LANCZOS
        )
        tensor = pil_to_tensor(clean).unsqueeze(0).to(device, torch.float32) / 255
        inputs = {
            "clean": clean,
            **{
                name: to_pil_image(
                    (model(tensor)[0] * 255).round().to(torch.uint8).cpu()
                )
                for name, model in models.items()
            },
        }
        fidelity_metrics = {}
        for name, image in inputs.items():
            image.save(base / f"input_{name}.png")
            if name != "clean":
                delta = np.abs(
                    np.asarray(clean, dtype=np.int16)
                    - np.asarray(image, dtype=np.int16)
                )
                fidelity_metrics[name] = {
                    **fidelity(clean, image),
                    "mae_px": float(delta.mean()),
                    "max_px": int(delta.max()),
                }
        (base / "fidelity.json").write_text(
            json.dumps(fidelity_metrics, indent=2) + "\n"
        )
        if args.reuse_initial:
            cached_input = saved_control(cache, settings, "input_trained.png")
            if (
                cached_input is None
                or cached_input.tobytes() != inputs["initial"].tobytes()
            ):
                raise ValueError(
                    "Cached initial editor input differs from new initial weights"
                )
        clean_cond = editor.image_target(tensor)
        text = editor.encode_prompt([row["edit_prompt"]])
        with (base / "routing.jsonl").open("w") as file:
            for name, image in inputs.items():
                pixels = (
                    pil_to_tensor(image).unsqueeze(0).to(device, torch.float32) / 255
                )
                for seed in args.seeds:
                    routing = RoutingProbe(
                        range(editor.steps),
                        BLOCKS,
                        64,
                        clean_cond,
                        0.5,
                        1.0,
                    )
                    editor.predict(pixels, text, seed_generator(seed), routing=routing)
                    for position, stats in routing.results.items():
                        for block, (_, metrics) in stats.items():
                            measure = {
                                key: value.item() for key, value in metrics.items()
                            }
                            print(
                                json.dumps(
                                    {
                                        "case": case,
                                        "condition": name,
                                        "seed": seed,
                                        "position": position,
                                        "block": block,
                                        **measure,
                                    },
                                    allow_nan=False,
                                ),
                                file=file,
                            )
        print(f"{case}: PNG routing diagnostic complete", flush=True)
        if args.no_render:
            continue
        trials = []
        for role, prompt in prompts.items():
            for seed in args.seeds:
                images = {}
                for name, image in inputs.items():
                    prefix = f"{role}_{seed}"
                    cached = None
                    if name == "clean" or (name == "initial" and args.reuse_initial):
                        cache_label = name if name == "clean" else "trained"
                        cached = saved_control(
                            cache, settings, f"{prefix}_{cache_label}.png"
                        )
                    if cached is None:
                        cached = pipe(
                            image=image,
                            prompt=prompt,
                            width=size,
                            height=size,
                            num_inference_steps=24,
                            guidance_scale=4.0,
                            generator=seed_generator(seed),
                        ).images[0]
                    images[name] = cached
                    cached.save(base / f"{prefix}_{name}.png")
                trials.append((f"{role.capitalize()}\nSeed {seed}", prompt, images))
                print(f"{case}: {role} seed {seed} complete", flush=True)
        save_grid(base / "comparison.png", inputs, trials, case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    training = parser.add_mutually_exclusive_group(required=True)
    training.add_argument("--training", nargs=3, type=Path, metavar="DIR")
    training.add_argument("--single-training", type=Path, metavar="DIR")
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "data/ultraedit_freeform"
    )
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--reuse-initial", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[5, 17])
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reuse_initial and args.controls is None:
        parser.error("--reuse-initial requires --controls")
    evaluate(args)


if __name__ == "__main__":
    main()
