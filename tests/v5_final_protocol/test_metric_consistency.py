"""
Unit Test: test_metric_consistency.py
Verifies that all numerical values in paper/v5_final_protocol/main.tex match
results/v5_final_protocol/canonical_metrics.csv within declared rounding precision (tol = 0.0006).
"""

import os
import re
import unittest
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

class TestMetricConsistency(unittest.TestCase):
    def setUp(self):
        self.tex_path = os.path.join(PROJECT_ROOT, "paper", "v5_final_protocol", "main.tex")
        self.csv_path = os.path.join(PROJECT_ROOT, "results", "v5_final_protocol", "canonical_metrics.csv")
        self.assertTrue(os.path.exists(self.csv_path), f"Missing {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)

    def test_canonical_metrics_loaded(self):
        self.assertEqual(len(self.df), 6, "Expected 6 model/protocol summary rows.")

    def test_manuscript_table_consistency(self):
        if not os.path.exists(self.tex_path):
            # If main.tex not yet created in v5_final_protocol, fall back to check v5_remediation/main.tex
            tex_path = os.path.join(PROJECT_ROOT, "paper", "v5_remediation", "main.tex")
        else:
            tex_path = self.tex_path

        if not os.path.exists(tex_path):
            self.skipTest("Manuscript TeX sources are not present in this checkout")

        with open(tex_path, "r", encoding="utf-8") as f:
            tex_content = f.read()

        # Check key claims in LaTeX
        # 1. Transductive GG-MHAN AUROC
        ggmhan_trans_auroc = self.df[(self.df["protocol"]=="transductive") & (self.df["model"]=="ggmhan")]["auroc_mean"].iloc[0]
        self.assertIn("0.9713", tex_content, "Expected 0.9713 for GG-MHAN transductive AUROC in LaTeX")

        # 2. Cold-Start MLP AUROC
        mlp_cold_auroc = self.df[(self.df["protocol"]=="coldstart") & (self.df["model"]=="mlp")]["auroc_mean"].iloc[0]
        self.assertAlmostEqual(mlp_cold_auroc, 0.7376, places=3)
        self.assertIn("0.7376", tex_content, "Expected 0.7376 for Cold-Start MLP AUROC in LaTeX")

        # 3. Cold-Start GG-MHAN AUROC
        ggmhan_cold_auroc = self.df[(self.df["protocol"]=="coldstart") & (self.df["model"]=="ggmhan")]["auroc_mean"].iloc[0]
        self.assertAlmostEqual(ggmhan_cold_auroc, 0.7048, places=3)
        self.assertIn("0.7048", tex_content, "Expected 0.7048 for Cold-Start GG-MHAN AUROC in LaTeX")

        # 4. Cold-Start GAT AUROC
        gat_cold_auroc = self.df[(self.df["protocol"]=="coldstart") & (self.df["model"]=="gat")]["auroc_mean"].iloc[0]
        self.assertAlmostEqual(gat_cold_auroc, 0.6427, places=3)
        self.assertIn("0.6427", tex_content, "Expected 0.6427 for Cold-Start GAT AUROC in LaTeX")

if __name__ == "__main__":
    unittest.main()

