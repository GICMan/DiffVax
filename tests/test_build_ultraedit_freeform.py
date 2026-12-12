import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts import build_ultraedit_freeform as builder


def png(color, compression):
    buffer = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(
        buffer, format="PNG", compress_level=compression
    )
    return buffer.getvalue()


class UltraEditTests(unittest.TestCase):
    def test_source_identity_ignores_png_encoding(self):
        one = png((1, 2, 3), 1)
        two = png((1, 2, 3), 9)
        self.assertNotEqual(one, two)
        self.assertEqual(builder.source_identity(one), builder.source_identity(two))

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_split_quota_dedup_and_resume(self):
        import pyarrow as pa
        import pyarrow.parquet as parquet

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            cache = root / "cache"
            output.mkdir()
            cache.mkdir()
            targets = {"train": 2, "validation": 1, "test": 1}
            seed = 5
            found = {}
            for red in range(256):
                data = png((red, 0, 0), 1)
                digest, _ = builder.source_identity(data)
                split = builder.assign_split(digest, seed, targets)
                found.setdefault(split, (red, data))
                if len(found) == 3:
                    break
            train_red, train_data = found["train"]
            images = [train_data, png((train_red, 0, 0), 9), train_data]
            images.extend(found[name][1] for name in ("validation", "test"))
            filename = "data/FreeForm-00000-of-00001.parquet"
            parquet.write_table(
                pa.table(
                    {
                        "edit_prompt": [
                            "edit one",
                            "edit one",
                            "edit two",
                            "val",
                            "test",
                        ],
                        "source_image": [{"bytes": image} for image in images],
                    }
                ),
                cache / Path(filename).name,
            )
            args = (output, targets, seed, "revision", [(filename, 0)], cache, 1)
            result = builder.build(*args)
            self.assertTrue(result["complete"])
            self.assertEqual(result["rows"], targets)
            self.assertEqual(result["unique_images"], dict.fromkeys(targets, 1))
            rows = []
            for split in targets:
                records = (output / split / "metadata.jsonl").read_text().splitlines()
                rows.extend(json.loads(record) for record in records)
            self.assertEqual([row["source_row"] for row in rows], [0, 2, 3, 4])
            self.assertEqual(rows[0]["file_name"], rows[1]["file_name"])
            self.assertEqual(builder.build(*args), result)


if __name__ == "__main__":
    unittest.main()
