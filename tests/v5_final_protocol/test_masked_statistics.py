"""
Unit Test: test_masked_statistics.py
Verifies that statistical testing values in masked_statistical_tests.csv match
the exact recomputation from masked_protocol_5seeds_summary.csv and canonical_per_seed_metrics.csv.
"""

import os
import unittest
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

class TestMaskedStatistics(unittest.TestCase):
    def setUp(self):
        self.masked_csv = os.path.join(PROJECT_ROOT, "results", "v5_remediation", "target_edge_masking", "masked_protocol_5seeds_summary.csv")
        self.stats_csv = os.path.join(PROJECT_ROOT, "results", "v5_final_protocol", "masked_statistical_tests.csv")
        self.assertTrue(os.path.exists(self.masked_csv), f"Missing {self.masked_csv}")
        self.assertTrue(os.path.exists(self.stats_csv), f"Missing {self.stats_csv}")

    def test_ggmhan_vs_gat_masked(self):
        df_masked = pd.read_csv(self.masked_csv)
        df_stats = pd.read_csv(self.stats_csv)

        seeds = [42, 123, 999, 2026, 3407]
        ggmhan_vals = [float(df_masked[(df_masked['model']=='ggmhan')&(df_masked['seed']==s)]['test_auroc'].iloc[0]) for s in seeds]
        gat_vals = [float(df_masked[(df_masked['model']=='gat')&(df_masked['seed']==s)]['test_auroc'].iloc[0]) for s in seeds]

        diffs = np.array(ggmhan_vals) - np.array(gat_vals)
        mean_diff = np.mean(diffs)
        se_diff = np.std(diffs, ddof=1) / np.sqrt(len(diffs))
        t_stat = mean_diff / se_diff
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(diffs) - 1))

        # Check row in df_stats
        row = df_stats[df_stats["comparison"] == "GG-MHAN (Masked) vs GAT (Masked)"].iloc[0]

        self.assertAlmostEqual(mean_diff, row["mean_difference"], places=6)
        self.assertAlmostEqual(t_stat, row["t_statistic"], places=4)
        self.assertAlmostEqual(p_val, row["t_p_value"], places=6)
        self.assertGreater(t_stat, 17.0, "t-statistic should be approximately 17.68")
        self.assertLess(p_val, 1e-4, "p-value should be ~6.01e-5")

    def test_wilcoxon_bound(self):
        df_stats = pd.read_csv(self.stats_csv)
        row = df_stats[df_stats["comparison"] == "GG-MHAN (Masked) vs GAT (Masked)"].iloc[0]
        # Ensure Wilcoxon p is reported as exactly 0.0625 and NOT claimed < 0.05
        self.assertAlmostEqual(row["wilcoxon_p_value"], 0.0625, places=4)

if __name__ == "__main__":
    unittest.main()

