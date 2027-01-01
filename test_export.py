"""Check CSV contents against the exact experiment embedded in the report."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import train


class ExportTests(unittest.TestCase):
    def test_csv_preserves_all_held_out_predictions(self):
        with TemporaryDirectory() as directory:
            html = Path(directory) / "report.html"
            path = Path(directory) / "metrics" / "holdout.csv"
            with redirect_stdout(StringIO()):
                train.main(["--seed", "71", "--output", str(html), "--csv", str(path)])
            script = html.read_text(encoding="utf-8").split("const report=", 1)[1]
            report, _ = json.JSONDecoder().raw_decode(script)
            with path.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                records = list(reader)
                self.assertEqual(len(set(reader.fieldnames)), 6 + 2 * len(train.FEATURES))

        self.assertEqual(len(records), 80)
        self.assertEqual(len({r["project_id"] for r in records}), 80)
        for record, row in zip(records, report["rows"], strict=True):
            self.assertEqual(int(record["seed"]), 71)
            self.assertEqual(int(record["project_id"]), row["id"])
            self.assertEqual(int(record["outcome"]), row["label"])
            self.assertEqual(float(record["probability"]), row["score"])
            self.assertEqual(float(record["bias"]), row["bias"])
            self.assertEqual(float(record["margin"]), row["margin"])
            for i, feature in enumerate(train.FEATURES):
                name = feature.lower().replace(" ", "_")
                self.assertEqual(int(record[name]), row["kpis"][i])
                self.assertEqual(float(record["shap_" + name]), row["impact"][i])

    def test_same_output_is_rejected_before_writing(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text("existing data", encoding="utf-8")
            with self.assertRaises(SystemExit) as err, redirect_stderr(StringIO()):
                train.main(["--output", str(path), "--csv", str(path)])
            self.assertEqual(err.exception.code, 2)
            self.assertEqual(path.read_text(encoding="utf-8"), "existing data")

    def test_invalid_seeds_fail_before_training(self):
        for seed in ("-1", "2147483648"):
            with self.subTest(seed=seed), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as err:
                    train.main(["--seed", seed])
                self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
