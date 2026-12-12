import json
import tempfile
import unittest
from pathlib import Path

from scripts import benchmark_pico_banana_fidelity as benchmark


class PicoBananaBenchmarkTests(unittest.TestCase):
    def test_validation_rejects_each_kind_of_training_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = root / "training_rows.jsonl"
            validation = root / "validation/metadata.jsonl"
            validation.parent.mkdir()
            train_row = {key: f"train-{key}" for key in benchmark.SOURCE_KEYS}
            val_row = {key: f"val-{key}" for key in benchmark.SOURCE_KEYS}
            train.write_text(json.dumps(train_row) + "\n")
            for key in benchmark.SOURCE_KEYS:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    validation.write_text(json.dumps({**val_row, key: train_row[key]}))
                    benchmark.load_validation(root, [train], 1)
            validation.write_text(json.dumps(val_row))
            self.assertEqual(benchmark.load_validation(root, [train], 1)[1], [val_row])

    def test_summary_reports_tukey_outliers_and_counts_infinite_psnr(self):
        rows = [
            {"psnr": value, "open_images_id": str(i), "file_name": f"{i}.png"}
            for i, value in enumerate([5, 10, 10, 10, 10, 11, 11, 11, 18, float("inf")])
        ]
        result = benchmark.describe(rows, "psnr")
        self.assertEqual(result["finite_count"], 9)
        self.assertEqual(result["nonfinite_count"], 1)
        self.assertEqual(result["lower_outlier_count"], 1)
        self.assertEqual(result["upper_outlier_count"], 1)
        self.assertEqual(result["lowest_5"][0]["open_images_id"], "0")


if __name__ == "__main__":
    unittest.main()
