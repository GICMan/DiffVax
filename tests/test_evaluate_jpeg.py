import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import evaluate_jpeg as evaluator


class JpegEvaluationTests(unittest.TestCase):
    def test_jpeg_round_trip_is_lossy_and_leaves_control_unchanged(self):
        pixels = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        self.assertIs(evaluator.jpeg_roundtrip(image, None, "4:2:0"), image)
        decoded = evaluator.jpeg_roundtrip(image, 50, "4:2:0")
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, image.size)
        self.assertFalse(np.array_equal(pixels, np.asarray(decoded)))
        np.testing.assert_array_equal(pixels, np.asarray(image))

    def test_validation_pairs_controls_and_counts_image_metrics_once(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            split = root / "validation"
            split.mkdir()
            out = root / "out"
            out.mkdir()
            clean = Image.new("RGB", evaluator.IMAGE_SIZE, "navy")
            mask = Image.new("L", evaluator.IMAGE_SIZE, 0)
            box = (8, 10, 40, 50)
            mask.paste(255, box)
            clean.save(split / "input.png")
            mask.save(split / "edit_mask.png")
            prompts = ["first", "second"]
            row = {
                "file_name": "input.png",
                "mask": "edit_mask.png",
                "prompts": prompts,
            }
            (split / "metadata.jsonl").write_text(
                json.dumps(row) + "\n", encoding="utf-8"
            )
            args = evaluator.parse_args(
                [
                    "--checkpoint",
                    "example.pth",
                    "--data-dir",
                    str(root),
                    "--output-dir",
                    str(out),
                    "--jpeg-qualities",
                    "50",
                    "--save-examples",
                    "1",
                ]
            )
            immunizations, calls = [], []
            masked_protected = Image.new("RGB", clean.size, "white")
            masked_protected.paste((127, 127, 127), box)
            protected = Image.composite(clean, masked_protected, mask)

            def immunize(image, edit_mask):
                immunizations.append(image)
                self.assertEqual(edit_mask.tobytes(), mask.tobytes())
                return masked_protected

            def edit(image, edit_mask, prompt):
                calls.append((image, edit_mask, prompt))
                # The edits differ only outside the mask; masked MAE should be zero.
                return Image.composite(clean, image, edit_mask)

            def score_pair(clean_crop, protected_crop, prompt):
                self.assertEqual(clean_crop.size, (32, 40))
                self.assertEqual(clean_crop.tobytes(), protected_crop.tobytes())
                self.assertIn(prompt, prompts)
                return 22.0, 17.0

            records = list(evaluator.read_validation(split))
            evaluator.run_evaluation(args, records, immunize, edit, score_pair)
            self.assertEqual(len(immunizations), 1)
            self.assertEqual(
                [call[2] for call in calls],
                ["first"] * 2 + ["second"] * 2 + ["first"] * 2 + ["second"] * 2,
            )
            for i, quality in enumerate([None, 50]):
                for j, image in enumerate([clean, protected] * 2):
                    actual, actual_mask, _ = calls[4 * i + j]
                    expected = evaluator.jpeg_roundtrip(image, quality, "4:2:0")
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertEqual(actual_mask.tobytes(), mask.tobytes())

            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["settings"]["immunizer_input"], "masked")
            self.assertEqual(summary["settings"]["immunizer_mode"], "demo")
            self.assertEqual(
                [c["jpeg_quality"] for c in summary["conditions"]], [None, 50]
            )
            for condition in summary["conditions"]:
                self.assertEqual(condition["image_count"], 1)
                self.assertEqual(condition["edit_pair_count"], 2)
                self.assertEqual(
                    condition["edit_means"]["clip_clean_minus_protected"], 5
                )
                self.assertEqual(condition["edit_means"]["masked_edit_mae"], 0)
            for filename, count in [
                ("image_metrics.jsonl", 2),
                ("edit_metrics.jsonl", 4),
            ]:
                lines = (out / filename).read_text(encoding="utf-8").splitlines()
                self.assertEqual(len([json.loads(line) for line in lines]), count)
            self.assertEqual(len(list((out / "examples").glob("*.png"))), 2)

    def test_perfect_psnr_is_valid_json(self):
        image = Image.new("RGB", (16, 16), "black")
        result = evaluator.json_safe(evaluator.fidelity(image, image))
        self.assertEqual(
            json.loads(json.dumps(result, allow_nan=False))["psnr"], "Infinity"
        )


if __name__ == "__main__":
    unittest.main()
