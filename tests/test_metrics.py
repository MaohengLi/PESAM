import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from affect_trajectory.metrics import (
    bootstrap_metric_ci,
    classification_metrics,
    metrics,
    seed_mean_ci,
)


class MetricsContract(unittest.TestCase):
    def test_dual_binary_protocols_and_acc3(self):
        # Exact zero is negative for MMSA Acc-2 and non-negative for CICA
        # Acc-2.  Acc-3 uses the standard +/-0.1 SIMS thresholds.
        y = np.asarray([-1.0, -0.2, 0.0, 0.05, 0.2])
        p = np.asarray([-1.0, 0.2, 0.0, -0.2, 0.2])
        result = classification_metrics(y, p)
        self.assertAlmostEqual(result["acc2_mmsa_zero_negative"], 60.0)
        self.assertAlmostEqual(result["acc2_cica_zero_positive"], 60.0)
        self.assertAlmostEqual(result["acc3"], 60.0)
        self.assertEqual(result["f1"], result["f1_cica"])
        self.assertIn("f1_mmsa_macro", result)
        self.assertIn("f1_cica_macro", result)

    def test_bootstrap_is_reproducible(self):
        y = np.linspace(-1.0, 1.0, 10)
        p = y + 0.05
        left = bootstrap_metric_ci(y, p, n_bootstrap=20, seed=7, chunk_size=5)
        right = bootstrap_metric_ci(y, p, n_bootstrap=20, seed=7, chunk_size=5)
        self.assertEqual(left, right)
        self.assertEqual(len(left["mae"]), 2)

    def test_seed_ci_singleton(self):
        summary = seed_mean_ci([3.0])
        self.assertEqual(summary["ci95"], [3.0, 3.0])

    def test_full_metrics_keeps_regression_keys(self):
        result = metrics([1.0, -1.0], [1.0, -1.0])
        self.assertEqual(result["ccc"], 1.0)
        self.assertEqual(result["acc2"], 100.0)
        self.assertEqual(result["acc3"], 100.0)


if __name__ == "__main__":
    unittest.main()

