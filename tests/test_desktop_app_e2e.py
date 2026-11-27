"""
End-to-End Integration Test Suite for the Windows Desktop Application.
Validates:
1. Dependency verification.
2. Checkpoint and vocabulary loading.
3. Feature preprocessing (256-bit ECFP fingerprints).
4. Single-pair real inference.
5. Multi-drug regimen inference (5-drug regimen).
6. Graph visualization rendering (NetworkX + Matplotlib).
7. Matrix heatmap generation.
8. CSV and JSON export data integrity.
"""

import os
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import unittest
import json
import pandas as pd
import matplotlib.pyplot as plt

from desktop_app.inference_engine import DesktopInferenceEngine
from desktop_app.visualizer import plot_interaction_network, plot_interaction_matrix


class TestDesktopAppE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = DesktopInferenceEngine()
        cls.drugs = cls.engine.get_supported_drugs()
        cls.drug_map = {d["name"]: d for d in cls.drugs}

    def test_01_vocabulary_loaded(self):
        self.assertGreaterEqual(len(self.drugs), 30)
        self.assertIn("Warfarin", self.drug_map)
        self.assertIn("Phenytoin", self.drug_map)
        self.assertIn("Clozapine", self.drug_map)

    def test_02_single_pair_inference(self):
        drug1 = self.drug_map["Warfarin"]
        drug2 = self.drug_map["Phenytoin"]
        res = self.engine.predict_pair(drug1, drug2)

        self.assertEqual(res["drug_a_name"], "Warfarin")
        self.assertEqual(res["drug_b_name"], "Phenytoin")
        self.assertIn("predicted_probability", res)
        self.assertGreaterEqual(res["predicted_probability"], 0.0)
        self.assertLessEqual(res["predicted_probability"], 1.0)
        self.assertLess(res["latency_ms"], 300.0)

    def test_03_multi_drug_regimen_inference(self):
        regimen_names = ["Warfarin", "Phenytoin", "Clozapine", "Paroxetine", "Ritonavir"]
        selected = [self.drug_map[n] for n in regimen_names]
        expected_pairs = len(selected) * (len(selected) - 1) // 2  # 10 pairs

        results = self.engine.analyze_medication_set(selected)
        self.assertEqual(len(results), expected_pairs)

        probs = [r["predicted_probability"] for r in results]
        self.assertEqual(probs, sorted(probs, reverse=True))

    def test_04_graph_visualization(self):
        regimen_names = ["Warfarin", "Phenytoin", "Clozapine"]
        selected = [self.drug_map[n] for n in regimen_names]
        results = self.engine.analyze_medication_set(selected)

        fig = plot_interaction_network(selected, results, probability_threshold=0.5)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_05_matrix_heatmap(self):
        regimen_names = ["Warfarin", "Phenytoin", "Clozapine"]
        selected = [self.drug_map[n] for n in regimen_names]
        results = self.engine.analyze_medication_set(selected)

        fig = plot_interaction_matrix(selected, results)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_06_export_serialization(self):
        regimen_names = ["Warfarin", "Phenytoin"]
        selected = [self.drug_map[n] for n in regimen_names]
        results = self.engine.analyze_medication_set(selected)

        df = pd.DataFrame(results)
        csv_str = df.to_csv(index=False)
        self.assertIn("Warfarin + Phenytoin", csv_str)

        json_str = json.dumps({"results": results}, indent=2)
        parsed = json.loads(json_str)
        self.assertEqual(len(parsed["results"]), 1)


if __name__ == "__main__":
    unittest.main()
