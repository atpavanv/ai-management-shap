import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import train


class Experiment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = train.explain()
        cls.rows = cls.report["rows"]

    def test_synthetic_inputs(self):
        x, y = train.simulate()
        self.assertEqual(x.shape, (400, 8))
        self.assertTrue(((x >= 0) & (x <= 100)).all())
        self.assertEqual(set(y), {0, 1})

    def test_disjoint_holdout(self):
        fit, test = train.split()
        self.assertEqual(len(fit), 320)
        self.assertEqual(len(test), 80)
        self.assertEqual(set(fit) & set(test), set())
        self.assertEqual(set(fit) | set(test), set(range(400)))
        self.assertEqual([r["id"] for r in self.rows], (test + 1).tolist())

    def test_shap_sums_to_margin_and_recovers_probability(self):
        for r in self.rows:
            self.assertEqual(len(r["impact"]), 8)
            margin = r["bias"] + sum(r["impact"])
            self.assertAlmostEqual(margin, r["margin"], places=5)
            self.assertAlmostEqual(1 / (1 + math.exp(-margin)), r["score"], places=5)

    def test_probability_metrics(self):
        fit, test = train.split()
        _, y = train.simulate()
        observed = np.array([r["label"] for r in self.rows])
        np.testing.assert_array_equal(observed, y[test])
        p = np.array([r["score"] for r in self.rows])
        self.assertAlmostEqual(self.report["brier"], np.mean((observed - p) ** 2))
        self.assertAlmostEqual(self.report["baseline_brier"],
                               np.mean((observed - y[fit].mean()) ** 2))

    def test_reproducible_training(self):
        self.assertEqual(self.report, train.explain())

    def test_seed_changes_records_and_holdout(self):
        first, _ = train.simulate(seed=42)
        second, _ = train.simulate(seed=71)
        self.assertFalse(np.array_equal(first, second))
        self.assertFalse(np.array_equal(train.split(42)[1], train.split(71)[1]))

    def test_inline_data_survives_script_like_text(self):
        data = {"note": "</script><script>example</script>"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "report.html"
            train.render(data, path)
            html = path.read_text(encoding="utf-8")
        payload = html.split("const report=", 1)[1].split(";\n", 1)[0]
        self.assertNotIn("</script>", payload)
        self.assertEqual(json.loads(payload), data)

    def test_offline_export(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.html"
            train.render(self.report, path)
            html = path.read_text(encoding="utf-8")
        self.assertNotIn("/*REPORT_DATA*/", html)
        payload = html.split("const report=", 1)[1].split(";\n", 1)[0]
        self.assertEqual(json.loads(payload), self.report)
        self.assertIn("Inspect a mistake", html)
        self.assertIn("Synthetic data", html)
        self.assertNotIn("<script src=", html)


if __name__ == "__main__":
    unittest.main()
