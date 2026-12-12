#!/usr/bin/env python3
"""Build a source-only Pico-Banana-400K single-turn subset for mask-free training."""

import argparse
import csv
import hashlib
import io
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit

import requests
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

MANIFEST = "https://ml-site.cdn-apple.com/datasets/pico-banana-300k/nb/jsonl/sft.jsonl"
OPEN_IMAGES_INDEX = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
OPEN_IMAGES_BUCKET = "https://open-images-dataset.s3.amazonaws.com/train"
STRATA = 48
WINDOW = 256 * 1024
MAX_WINDOW_ROUNDS = 4
MAX_IMAGE_BYTES = 32 * 1024 * 1024
TIMEOUT = (6, 12)
LOCAL = threading.local()


def session():
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(
            total=1, status_forcelist=(500, 502, 503, 504), backoff_factor=0.5
        )
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    return LOCAL.session


def metadata_range(start, end, total, etag):
    with session().get(
        MANIFEST,
        headers={
            "Range": f"bytes={start}-{end}",
            "If-Match": etag,
            "Accept-Encoding": "identity",
        },
        timeout=TIMEOUT,
        stream=True,
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"
            or response.headers.get("ETag") != etag
        ):
            raise RuntimeError(
                "Manifest changed or Apple CDN did not honor the byte range"
            )
        return response.content


def parse_window(data, start, end, total):
    # A range can start or end in the middle of a JSON line (including a UTF-8 rune).
    if start:
        data = data.partition(b"\n")[2]
    if end < total - 1:
        prefix, newline, _ = data.rpartition(b"\n")
        data = prefix if newline else b""
    for line in data.splitlines():
        row = json.loads(line)
        url = row["open_image_input_url"]
        prompt = row["text"].strip()
        parsed = urlsplit(url)
        match = re.fullmatch(r"/(?:\d+/)?(\d+)/(\d+)_[A-Za-z0-9_]+\.jpg", parsed.path)
        host = parsed.netloc.lower()
        if (
            prompt
            and parsed.scheme in {"http", "https"}
            and (host == "staticflickr.com" or host.endswith(".staticflickr.com"))
            and match
            and not (parsed.query or parsed.fragment)
        ):
            yield {
                "source_url": url,
                "flickr_photo_id": match[2],
                "edit_prompt": prompt,
                "edit_type": row["edit_type"],
            }


@contextmanager
def open_images_csv(path):
    if path:
        with path.open(encoding="utf-8", newline="") as file:
            yield file
    else:
        with session().get(OPEN_IMAGES_INDEX, timeout=TIMEOUT, stream=True) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            yield response.iter_lines(chunk_size=256 * 1024, decode_unicode=True)


def map_sources(candidates, index_path):
    # Apple maps source URLs to Open Images IDs.
    candidates_by_url = {row["source_url"]: row for row in candidates}
    with open_images_csv(index_path) as lines:
        for entry in csv.DictReader(lines):
            url = entry["OriginalURL"]
            if url in candidates_by_url and re.fullmatch(
                r"[0-9a-f]{16}", entry["ImageID"]
            ):
                candidates_by_url.pop(url).update(
                    open_images_id=entry["ImageID"],
                    source_author=entry["Author"],
                    source_license=entry["License"],
                    source_landing_url=entry["OriginalLandingURL"],
                )
                if not candidates_by_url:
                    break
    return [row for row in candidates if "open_images_id" in row]


def fetch_source(row):
    url = f"{OPEN_IMAGES_BUCKET}/{row['open_images_id']}.jpg"
    try:
        with session().get(url, timeout=TIMEOUT, stream=True) as response:
            if response.status_code != 200:
                return f"HTTP {response.status_code}", None
            with io.BytesIO() as data:
                for chunk in response.iter_content(chunk_size=128 * 1024):
                    if data.tell() + len(chunk) > MAX_IMAGE_BYTES:
                        return "oversize", None
                    data.write(chunk)
                data.seek(0)
                with Image.open(data) as image:
                    if image.format not in {"JPEG", "PNG", "WEBP"}:
                        return "unsupported format", None
                    if min(image.size) < 256 or image.width * image.height > 50_000_000:
                        return "unsupported dimensions", None
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    pixels = ImageOps.fit(rgb, (512, 512), Image.Resampling.LANCZOS)
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                with io.BytesIO() as png:
                    pixels.save(png, format="PNG", compress_level=1)
                    return digest, png.getvalue()
    except requests.RequestException:
        return "network error", None
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return "invalid image", None


SOURCE_KEYS = ("flickr_photo_id", "open_images_id", "source_sha256")


def read_source_keys(manifests):
    keys = {field: set() for field in SOURCE_KEYS}
    for path in manifests:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    row = json.loads(line)
                    for field in SOURCE_KEYS:
                        keys[field].add(row[field])
    return keys


def build(output, train, validation, seed, workers, index_path, exclude=()):
    targets = {"train": train, "validation": validation}
    excluded = read_source_keys(exclude)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output directory must be new or empty: {output}")
    with session().head(MANIFEST, timeout=TIMEOUT) as response:
        response.raise_for_status()
        total = int(response.headers["Content-Length"])
        etag = response.headers["ETag"]

    rng = random.Random(seed)
    ranges, skipped = [], Counter()
    photos = excluded["flickr_photo_id"]
    image_ids = excluded["open_images_id"]
    digests = excluded["source_sha256"]
    counts = dict.fromkeys(targets, 0)
    for split in targets:
        (output / split / "images").mkdir(parents=True)

    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        (output / "train/metadata.jsonl").open("x", encoding="utf-8") as train_file,
        (output / "validation/metadata.jsonl").open("x", encoding="utf-8") as val_file,
    ):
        files = {"train": train_file, "validation": val_file}
        for round_idx in range(MAX_WINDOW_ROUNDS):
            if counts == targets:
                break
            bounds = []
            segments = STRATA * MAX_WINDOW_ROUNDS
            for i in range(STRATA):
                segment = i * MAX_WINDOW_ROUNDS + round_idx
                lo = segment * total // segments
                hi = (segment + 1) * total // segments
                start = rng.randrange(lo, hi - WINDOW + 1)
                bounds.append((start, start + WINDOW - 1))
            ranges.extend(bounds)

            def read_window(bounds):
                start, end = bounds
                return list(
                    parse_window(
                        metadata_range(start, end, total, etag), start, end, total
                    )
                )

            candidates = [
                row for chunk in pool.map(read_window, bounds) for row in chunk
            ]
            rng.shuffle(candidates)
            unique_candidates = []
            for row in candidates:
                if row["flickr_photo_id"] not in photos:
                    photos.add(row["flickr_photo_id"])
                    unique_candidates.append(row)
            print(
                f"Manifest round {round_idx + 1}: {len(unique_candidates)} candidates",
                flush=True,
            )
            mapped = map_sources(unique_candidates, index_path)
            print(
                f"Matched {len(mapped)} URLs to individual Open Images objects",
                flush=True,
            )
            remaining = (
                row for row in mapped if row["open_images_id"] not in image_ids
            )
            for split, target in targets.items():
                while counts[split] < target:
                    batch = list(
                        islice(remaining, min(2 * workers, target - counts[split]))
                    )
                    if not batch:
                        break
                    for row, (digest, png) in zip(
                        batch, pool.map(fetch_source, batch), strict=True
                    ):
                        if png is None:
                            skipped[digest] += 1
                            continue
                        if row["open_images_id"] in image_ids or digest in digests:
                            skipped["excluded or duplicate source"] += 1
                            continue
                        image_ids.add(row["open_images_id"])
                        digests.add(digest)
                        name = f"images/{digest}.png"
                        (output / split / name).write_bytes(png)
                        print(
                            json.dumps(
                                {**row, "source_sha256": digest, "file_name": name}
                            ),
                            file=files[split],
                        )
                        counts[split] += 1
                    files[split].flush()
                    print(
                        f"{split}: {counts[split]}/{target}; skipped: {dict(skipped)}",
                        flush=True,
                    )
                    if skipped["HTTP 429"] >= workers:
                        raise RuntimeError("Source server rate limit reached")

    if counts != targets:
        raise RuntimeError(f"Not enough usable source images: {counts} vs {targets}")
    summary = {
        "dataset": "Pico-Banana-400K single-turn SFT",
        "manifest_url": MANIFEST,
        "open_images_index_url": OPEN_IMAGES_INDEX,
        "open_images_bucket": OPEN_IMAGES_BUCKET,
        "manifest_etag": etag,
        "manifest_size": total,
        "manifest_ranges": ranges,
        "manifest_bytes_requested": sum(end - start + 1 for start, end in ranges),
        "counts": counts,
        "seed": seed,
        "excluded_manifests": [
            {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in exclude
        ],
        "source_processing": "EXIF-oriented RGB; 512px Lanczos center crop; PNG",
        "skipped": dict(skipped),
        "split_manifest_sha256": {
            split: hashlib.sha256(
                (output / split / "metadata.jsonl").read_bytes()
            ).hexdigest()
            for split in counts
        },
    }
    temporary = output / "build_summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "build_summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train", type=int, default=5000)
    parser.add_argument("--validation", type=int, default=20)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument(
        "--open-images-index",
        type=Path,
        help="Use an existing Open Images train URL CSV",
    )
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="Exclude source identities and pixel hashes from this JSONL (repeatable)",
    )
    args = parser.parse_args()
    if args.train < 0 or min(args.validation, args.workers) < 1:
        parser.error(
            "--train must be nonnegative; --validation and --workers must be positive"
        )
    if args.train == 0 and not args.exclude_manifest:
        parser.error("Validation-only builds require at least one --exclude-manifest")
    build(
        args.output_dir,
        args.train,
        args.validation,
        args.seed,
        args.workers,
        args.open_images_index,
        args.exclude_manifest,
    )


if __name__ == "__main__":
    main()
