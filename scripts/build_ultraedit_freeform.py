#!/usr/bin/env python3
"""Download UltraEdit FreeForm sources and instructions into reproducible splits."""

import argparse
import hashlib
import io
import json
import os
import random
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

from PIL import Image

DATASET = "BleachNick/UltraEdit_500k"
REVISION = "8d78dc552b576027618ff2170c4c1d7bcaf27ad2"
HUB = "https://huggingface.co"
COLUMNS = ["edit_prompt", "source_image"]
SPLITS = ("train", "validation", "test")


class HttpRangeFile(io.RawIOBase):
    """Seekable HTTP reader for Parquet's footer and selected column chunks."""

    def __init__(self, session, url, size):
        super().__init__()
        self.session, self.url, self.size = session, url, size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = base[whence] + offset
        if position < 0:
            raise ValueError("Negative file position")
        self.position = position
        return position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        if not size:
            return b""
        start = self.position
        end = start + size - 1
        span = f"{start}-{end}"
        # A distinct query per range also avoids serving a cached, unrelated range.
        with self.session.get(
            self.url,
            params={"download": "true", "range": span},
            headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"},
            timeout=(15, 120),
            stream=True,
        ) as response:
            response.raise_for_status()
            if (
                response.status_code != 206
                or response.headers.get("Content-Range") != f"bytes {span}/{self.size}"
            ):
                raise OSError(f"Unexpected HTTP range response for {self.url}: {span}")
            data = response.content
        if len(data) != size:
            raise OSError(f"Short HTTP read for {self.url}: {span}")
        self.position += size
        return data


def get_shards(revision):
    import requests

    url = f"{HUB}/api/datasets/{DATASET}/revision/{revision}"
    response = requests.get(url, params={"blobs": "true"}, timeout=30)
    response.raise_for_status()
    info = response.json()
    shards = sorted(
        (entry["rfilename"], entry["size"])
        for entry in info["siblings"]
        if re.fullmatch(r"data/FreeForm-\d+-of-\d+\.parquet", entry["rfilename"])
    )
    if not shards:
        raise ValueError(f"No FreeForm shards found at {revision}")
    return info["sha"], shards


def cache_shard(shard, revision, cache_dir):
    import pyarrow as pa
    import pyarrow.parquet as parquet
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    filename, size = shard
    path = cache_dir / Path(filename).name
    if path.is_file():
        return path
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    url = f"{HUB}/datasets/{DATASET}/resolve/{revision}/{filename}"
    retries = Retry(
        total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
    )
    for attempt in range(3):
        try:
            with requests.Session() as session:
                session.mount("https://", HTTPAdapter(max_retries=retries))
                with HttpRangeFile(session, url, size) as remote:
                    source = parquet.ParquetFile(remote, pre_buffer=False)
                    schema = pa.schema(
                        [source.schema_arrow.field(key) for key in COLUMNS]
                    )
                    with parquet.ParquetWriter(temporary, schema) as output:
                        for batch in source.iter_batches(
                            batch_size=64, columns=COLUMNS, use_threads=False
                        ):
                            output.write_batch(batch)
            temporary.replace(path)
            return path
        except (OSError, requests.RequestException):
            temporary.unlink(missing_ok=True)
            if attempt == 2:
                raise


def cached_shards(shards, revision, cache_dir, workers):
    """Prefetch a bounded window without changing the order we consume shards."""
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        remaining = iter(shards)
        for shard in remaining:
            pending.append(
                (shard, pool.submit(cache_shard, shard, revision, cache_dir))
            )
            if len(pending) == workers:
                break
        while pending:
            shard, future = pending.popleft()
            yield shard, future.result()
            following = next(remaining, None)
            if following is not None:
                future = pool.submit(cache_shard, following, revision, cache_dir)
                pending.append((following, future))


def source_identity(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        if image.size != (512, 512):
            raise ValueError(f"Expected a 512x512 FreeForm image, got {image.size}")
        digest = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
        if suffix is None:
            raise ValueError(f"Unexpected source image format: {image.format}")
    return digest, suffix


def assign_split(digest, seed, targets):
    key = hashlib.sha256(f"{seed}:{digest}".encode()).digest()
    bucket = int.from_bytes(key[:8], "big") % sum(targets.values())
    for name, target in targets.items():
        if bucket < target:
            return name
        bucket -= target
    raise AssertionError("Unassigned split")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read_existing(manifest):
    """Resume from complete JSONL records; discard a torn final write if present."""
    if not manifest.exists():
        return []
    with manifest.open("rb+") as handle:
        data = handle.read()
        if data and not data.endswith(b"\n"):
            data = data[: data.rfind(b"\n") + 1]
            handle.truncate(len(data))
    return [json.loads(line) for line in data.splitlines()]


def build(output_dir, targets, seed, revision, shards, cache_dir, workers):
    import pyarrow.parquet as parquet

    manifests = {name: output_dir / name / "metadata.jsonl" for name in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)
    images = {name: {} for name in SPLITS}
    seen_pairs = {name: set() for name in SPLITS}
    last_shard = None
    skipped = 0

    def progress():
        return {
            "complete": counts == targets,
            "targets": targets,
            "rows": counts,
            "unique_images": {name: len(items) for name, items in images.items()},
            "last_processed_shard": last_shard,
            "skipped_invalid_images_this_run": skipped,
        }

    with ExitStack() as stack:
        writers = {}
        for name, manifest in manifests.items():
            (manifest.parent / "images").mkdir(parents=True, exist_ok=True)
            for row in read_existing(manifest):
                digest, prompt = row["source_sha256"], row["edit_prompt"]
                if assign_split(digest, seed, targets) != name:
                    raise ValueError(f"Source assigned to the wrong split: {digest}")
                images[name][digest] = row["file_name"]
                seen_pairs[name].add((digest, prompt))
                counts[name] += 1
            writers[name] = stack.enter_context(manifest.open("a", encoding="utf-8"))

        if counts == targets:
            print(f"Already complete: {counts}", flush=True)
            progress_path = output_dir / "progress.json"
            if progress_path.exists():
                old_progress = json.loads(progress_path.read_text(encoding="utf-8"))
                if old_progress.get("rows") == counts:
                    return old_progress
            return progress()

        shard_iterator = stack.enter_context(
            closing(cached_shards(shards, revision, cache_dir, workers))
        )
        for (filename, _), cached in shard_iterator:
            if counts == targets:
                break
            source_row = 0
            source = parquet.ParquetFile(cached)
            for batch in source.iter_batches(batch_size=64, columns=COLUMNS):
                for row in batch.to_pylist():
                    offset = source_row
                    source_row += 1
                    prompt = (row["edit_prompt"] or "").strip()
                    if not prompt or not row["source_image"]:
                        continue
                    image_bytes = row["source_image"].get("bytes")
                    if not image_bytes:
                        continue
                    try:
                        digest, suffix = source_identity(image_bytes)
                    except (OSError, ValueError):
                        skipped += 1
                        continue
                    name = assign_split(digest, seed, targets)
                    if (
                        counts[name] >= targets[name]
                        or (digest, prompt) in seen_pairs[name]
                    ):
                        continue
                    manifest = manifests[name]
                    relative = images[name].get(digest)
                    if relative is None:
                        relative = f"images/{digest[:2]}/{digest}{suffix}"
                        path = manifest.parent / relative
                        path.parent.mkdir(exist_ok=True)
                        temp = path.with_suffix(".partial")
                        temp.write_bytes(image_bytes)
                        temp.replace(path)
                        images[name][digest] = relative
                    record = {
                        "file_name": relative,
                        "edit_prompt": prompt,
                        "source_sha256": digest,
                        "source_shard": filename,
                        "source_row": offset,
                    }
                    writers[name].write(json.dumps(record, ensure_ascii=False) + "\n")
                    seen_pairs[name].add((digest, prompt))
                    counts[name] += 1
                    if counts == targets:
                        break
                if counts == targets:
                    break
            last_shard = filename
            for writer in writers.values():
                writer.flush()
            state = progress()
            write_json(output_dir / "progress.json", state)
            print(f"{filename}: {counts} ({sum(counts.values()):,} total)", flush=True)
            if counts == targets:
                break
    return progress()


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/ultraedit_freeform")
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/ultraedit_freeform")
    )
    parser.add_argument("--train", type=int, default=25_000)
    parser.add_argument("--validation", type=int, default=2_000)
    parser.add_argument("--test", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    targets = {name: getattr(args, name) for name in SPLITS}
    if args.workers < 1 or any(size < 1 for size in targets.values()):
        parser.error("Split sizes and --workers must be positive")

    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another builder is active for {root}") from None
        revision, shards = get_shards(args.revision)
        config = {
            "dataset": DATASET,
            "revision": revision,
            "seed": args.seed,
            "targets": targets,
            "columns": COLUMNS,
        }
        config_path = root / "build_config.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise SystemExit(
                    "Existing build config differs; use another output directory"
                )
        else:
            write_json(config_path, config)
        random.Random(args.seed).shuffle(shards)
        cache_dir = args.cache_dir / revision
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Building {targets} from {DATASET}@{revision} in {root}", flush=True)
        result = build(
            root, targets, args.seed, revision, shards, cache_dir, args.workers
        )
        write_json(root / "progress.json", result)
        if not result["complete"]:
            raise SystemExit(f"Ran out of eligible examples: {result['rows']}")
        print(f"Complete: {result['rows']}", flush=True)


if __name__ == "__main__":
    main()
