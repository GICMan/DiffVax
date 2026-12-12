#!/usr/bin/env python3
"""Measure clean-to-protected RGB fidelity on held-out Pico-Banana images."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .build_pico_banana import SOURCE_KEYS, read_source_keys
    from .evaluate_jpeg import fidelity
else:
    from build_pico_banana import SOURCE_KEYS, read_source_keys
    from evaluate_jpeg import fidelity

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_validation(data_dir, training_manifests, count):
    manifest = data_dir / "validation/metadata.jsonl"
    seen = read_source_keys(training_manifests)
    rows = [
        json.loads(line) for line in manifest.read_text().splitlines() if line.strip()
    ]
    if len(rows) != count:
        raise ValueError(f"Expected {count} validation rows, found {len(rows)}")
    for row in rows:
        for key in SOURCE_KEYS:
            if not row[key] or row[key] in seen[key]:
                raise ValueError(
                    f"Validation duplicate or training overlap: {key}={row[key]}"
                )
            seen[key].add(row[key])
    return manifest, rows


def read_source(path, row, size):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (size, size):
            raise ValueError(f"Expected preprocessed {size}px RGB input: {path}")
        pixels = np.array(image)
    if hashlib.sha256(pixels.tobytes()).hexdigest() != row["source_sha256"]:
        raise ValueError(f"Source hash mismatch: {path}")
    return pixels


def describe(rows, metric):
    finite = [row for row in rows if np.isfinite(row[metric])]
    result = {"finite_count": len(finite), "nonfinite_count": len(rows) - len(finite)}
    if not finite:
        return result
    scores = np.array([row[metric] for row in finite])
    p01, p05, q1, q2, q3, p95, p99 = np.percentile(scores, [1, 5, 25, 50, 75, 95, 99])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    ordered = sorted(finite, key=lambda row: row[metric])
    return {
        **result,
        "mean": float(scores.mean()),
        "sample_variance": float(scores.var(ddof=1)) if len(scores) > 1 else None,
        "sample_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
        "min": float(scores.min()),
        "max": float(scores.max()),
        "p01": float(p01),
        "p05": float(p05),
        "q1": float(q1),
        "median": float(q2),
        "q3": float(q3),
        "p95": float(p95),
        "p99": float(p99),
        "iqr": float(iqr),
        "tukey_lower_fence": float(lo),
        "tukey_upper_fence": float(hi),
        "lower_outlier_count": int((scores < lo).sum()),
        "upper_outlier_count": int((scores > hi).sum()),
        "lowest_5": [
            {k: row[k] for k in ("open_images_id", "file_name", metric)}
            for row in ordered[:5]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        help="Optional parent checkpoint for a paired fidelity comparison",
    )
    parser.add_argument("--exclude-manifest", action="append", default=[], type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.count, args.batch_size, args.workers) < 1:
        parser.error("Count, batch size and workers must be positive")

    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from diffvax.mask_free import MaskFreeDiffVax

    arms = {"final": args.training_dir}
    if args.baseline_dir:
        arms["baseline"] = args.baseline_dir
    training_manifests = [
        path / "training_rows.jsonl" for path in arms.values()
    ] + args.exclude_manifest
    manifest, rows = load_validation(args.data_dir, training_manifests, args.count)
    device = torch.device("cuda:0")
    models, checkpoints, size = {}, {}, None
    for name, directory in arms.items():
        settings = json.loads((directory / "summary.json").read_text())
        if size is not None and size != settings["size"]:
            raise ValueError("Checkpoint input sizes differ")
        size = settings["size"]
        path = directory / "mask_free_diffvax.pth"
        model = MaskFreeDiffVax(settings["epsilon_px"])
        model.network.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        models[name] = model.to(device).eval()
        checkpoints[name] = {
            "path": str(path.resolve()),
            "sha256": sha256(path),
            "epsilon_px": settings["epsilon_px"],
        }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    with torch.inference_mode(), ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            pixels = list(
                pool.map(
                    lambda row: read_source(
                        args.data_dir / "validation" / row["file_name"], row, size
                    ),
                    batch,
                )
            )
            inputs = (
                torch.from_numpy(np.stack(pixels))
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(device, torch.float32)
                / 255
            )
            scores = {}
            for name, model in models.items():
                values = model(inputs)
                if not torch.isfinite(values).all():
                    raise ValueError(
                        f"Nonfinite checkpoint output: {name}, row {start}"
                    )
                outputs = (
                    (values * 255)
                    .round()
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                scores[name] = list(pool.map(fidelity, pixels, outputs))
            for i, row in enumerate(batch):
                record = {
                    key: row[key] for key in (*SOURCE_KEYS, "file_name", "edit_type")
                }
                for name, pairs in scores.items():
                    record.update(
                        {f"{name}_{key}": value for key, value in pairs[i].items()}
                    )
                if "baseline" in scores:
                    for key in scores["final"][i]:
                        a, b = scores["final"][i][key], scores["baseline"][i][key]
                        record[f"delta_{key}"] = (
                            a - b if np.isfinite([a, b]).all() else float("nan")
                        )
                records.append(record)
            if len(records) % 100 == 0 or len(records) == len(rows):
                print(
                    f"Scored {len(records)}/{len(rows)} validation images", flush=True
                )

    with (args.output_dir / "per_sample.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    groups = [*arms, *(["delta"] if "baseline" in arms else [])]
    report = {
        "dataset": "Pico-Banana-400K single-turn SFT",
        "split": "validation",
        "samples": len(records),
        "validation_manifest": {
            "path": str(manifest.resolve()),
            "sha256": sha256(manifest),
        },
        "checked_against": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in training_manifests
        ],
        "disjointness_keys": SOURCE_KEYS,
        "checkpoints": checkpoints,
        "size": size,
        "comparison": (
            "Clean vs. protected, rounded 8-bit RGB, no editor/JPEG/mask; "
            "delta = final minus baseline"
        ),
        "metrics": {
            f"{group}_{metric}": describe(records, f"{group}_{metric}")
            for group in groups
            for metric in ("ssim", "psnr")
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
