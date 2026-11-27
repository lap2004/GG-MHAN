"""
Unit tests for V3 data splitters and leakage prevention.
"""

import os
import sys
import unittest
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.splitters import pair_disjoint_split, stratified_drug_disjoint_split


class TestV3Splitters(unittest.TestCase):
    def setUp(self):
        # Synthetic mock pairs for testing split assertions
        np.random.seed(42)
        self.num_drugs = 50
        self.pairs = []
        self.labels = []
        for u in range(self.num_drugs):
            for v in range(u + 1, self.num_drugs):
                self.pairs.append((u, v))
                self.labels.append(1 if (u + v) % 2 == 0 else 0)

    def test_pair_disjoint_zero_overlap(self):
        splits = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_set = set(splits["train"][0])
        val_set = set(splits["val"][0])
        test_set = set(splits["test"][0])

        self.assertEqual(len(train_set.intersection(test_set)), 0)
        self.assertEqual(len(train_set.intersection(val_set)), 0)
        self.assertEqual(len(val_set.intersection(test_set)), 0)
        self.assertEqual(len(train_set) + len(val_set) + len(test_set), len(self.pairs))

    def test_drug_disjoint_zero_node_overlap(self):
        splits = stratified_drug_disjoint_split(self.num_drugs, self.pairs, self.labels, test_drug_ratio=0.2, seed=42)
        tr_drugs = splits["train_drugs"]
        te_drugs = splits["test_drugs"]

        # Assert disjoint sets
        self.assertEqual(len(tr_drugs.intersection(te_drugs)), 0)

        # Assert both classes present in test set
        test_l = splits["test"][1]
        self.assertGreater(sum(test_l), 0)
        self.assertGreater(len(test_l) - sum(test_l), 0)


if __name__ == "__main__":
    unittest.main()
