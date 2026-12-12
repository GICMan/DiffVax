import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import build_pico_banana as builder


def sft_row(photo_id, host="farm3.staticflickr.com"):
    return {
        "open_image_input_url": f"https://{host}/8/5310/{photo_id}_foo_o.jpg",
        "text": " Change the café sign. ",
        "edit_type": "Text edit",
        "output_image": "not-downloaded.png",
    }


class PicoBananaTests(unittest.TestCase):
    def test_window_discards_partial_rows_and_non_flickr_hosts(self):
        rows = [sft_row(1), sft_row(2), sft_row(3, "other.example"), sft_row(4)]
        data = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode()
        start = data.index("é".encode()) + 1
        end = data.rindex(b"Change") + 3
        result = list(
            builder.parse_window(data[start : end + 1], start, end, len(data))
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["flickr_photo_id"], "2")
        self.assertEqual(result[0]["edit_prompt"], "Change the café sign.")
        self.assertNotIn("output_image", result[0])

    def test_build_requests_only_needed_sources_and_deduplicates(self):
        data = b"\n".join(json.dumps(sft_row(i)).encode() for i in range(12)) + b"\n"
        rows = list(builder.parse_window(data, 0, len(data) - 1, len(data)))
        for row in rows:
            row["open_images_id"] = row["flickr_photo_id"]
        responses = [("HTTP 404", None), ("a", b"one"), ("a", b"one"), ("b", b"two")]

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(builder, "STRATA", 1),
            patch.object(builder, "WINDOW", 1),
            patch.object(builder, "session") as session,
            patch.object(builder, "metadata_range", return_value=b""),
            patch.object(builder, "parse_window", return_value=rows),
            patch.object(builder, "map_sources", side_effect=lambda rows, _: rows),
            patch.object(builder, "fetch_source", side_effect=responses) as fetch,
        ):
            response = session.return_value.head.return_value.__enter__.return_value
            response.headers = {"Content-Length": str(len(data)), "ETag": '"version"'}
            root = Path(temporary) / "subset"
            builder.build(root, 1, 1, 5, 1, None)
            self.assertEqual(fetch.call_count, 4)
            summary = json.loads((root / "build_summary.json").read_text())
            self.assertEqual(summary["counts"], {"train": 1, "validation": 1})
            self.assertEqual(summary["skipped"]["excluded or duplicate source"], 1)
            for split, digest in [("train", "a"), ("validation", "b")]:
                manifest = (root / split / "metadata.jsonl").read_bytes()
                self.assertEqual(json.loads(manifest)["source_sha256"], digest)
                self.assertEqual(
                    summary["split_manifest_sha256"][split],
                    hashlib.sha256(manifest).hexdigest(),
                )
                self.assertEqual(len(list((root / split / "images").iterdir())), 1)

    def test_validation_only_excludes_training_ids_and_pixel_hashes(self):
        def candidate(photo, image):
            return {"flickr_photo_id": photo, "open_images_id": image}

        excluded = {
            **candidate("seen-photo", "seen-image"),
            "source_sha256": "seen-pixels",
        }
        rows = [
            candidate("seen-photo", "new-image"),
            candidate("new-photo", "seen-image"),
            candidate("alias-photo", "alias-image"),
            candidate("heldout-photo", "heldout-image"),
        ]
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(builder, "STRATA", 1),
            patch.object(builder, "WINDOW", 1),
            patch.object(builder, "session") as session,
            patch.object(builder, "metadata_range", return_value=b""),
            patch.object(builder, "parse_window", return_value=rows),
            patch.object(builder, "map_sources", side_effect=lambda rows, _: rows),
            patch.object(
                builder,
                "fetch_source",
                side_effect=lambda row: {
                    "alias-image": ("seen-pixels", b"alias"),
                    "heldout-image": ("new-pixels", b"heldout"),
                }[row["open_images_id"]],
            ) as fetch,
        ):
            response = session.return_value.head.return_value.__enter__.return_value
            response.headers = {"Content-Length": "100", "ETag": '"version"'}
            root = Path(temporary)
            train = root / "training.jsonl"
            train.write_text(json.dumps(excluded))
            output = root / "subset"
            builder.build(output, 0, 1, 5, 1, None, [train])
            fetched = [call.args[0]["open_images_id"] for call in fetch.call_args_list]
            self.assertIn("heldout-image", fetched)
            self.assertLessEqual(set(fetched), {"alias-image", "heldout-image"})
            self.assertEqual((output / "train/metadata.jsonl").read_text(), "")
            val = json.loads((output / "validation/metadata.jsonl").read_text())
            self.assertEqual(val["source_sha256"], "new-pixels")


if __name__ == "__main__":
    unittest.main()
