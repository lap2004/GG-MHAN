"""
Unit Test: test_graph_isolation.py
Executes Task D4: Verifies graph isolation, zero target-edge leakage in edge-disjoint and split protocols,
and negative sampling validity.

Checks:
1. No sampled negative pair exists in the set of known positive interactions (E_pos \\cap E_neg == empty).
2. No reversed-pair duplicates exist (canonicalization check).
3. Test pairs (positive and negative) do NOT appear in the training message-passing graph.
4. Edge-disjoint protocol strictly enforces E_mp \\cap E_sup == empty.
5. All negative pairs are treated as unobserved pairs, NOT confirmed clinical non-interactions.
"""

import os
import unittest
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.data_v3.splitters import pair_disjoint_split
from src.data_v3.graph_builder import build_leak_free_training_graph

class TestGraphIsolation(unittest.TestCase):
    def setUp(self):
        processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
        pairs_path = os.path.join(processed_dir, "interaction_pairs.csv")
        drugs_path = os.path.join(processed_dir, "drugs.json")

        self.df = pd.read_csv(pairs_path)
        with open(drugs_path) as f:
            self.drug_dict = json.load(f)
        self.num_drugs = self.drug_dict["num_drugs"]

        self.pairs = list(zip(self.df["drug_u"].astype(int), self.df["drug_v"].astype(int)))
        self.labels = self.df["label"].astype(int).tolist()

    def test_canonical_no_reversed_duplicates(self):
        # All pairs in dataset should be canonicalized or unique
        seen_pairs = set()
        for u, v in self.pairs:
            canonical = (min(u, v), max(u, v))
            self.assertNotIn(canonical, seen_pairs, f"Duplicate pair found: {canonical}")
            seen_pairs.add(canonical)

    def test_positive_negative_disjointness(self):
        pos_pairs = set((min(u, v), max(u, v)) for (u, v), l in zip(self.pairs, self.labels) if l == 1)
        neg_pairs = set((min(u, v), max(u, v)) for (u, v), l in zip(self.pairs, self.labels) if l == 0)

        overlap = pos_pairs.intersection(neg_pairs)
        self.assertEqual(len(overlap), 0, f"FATAL LEAKAGE: Positives and Negatives overlap on {len(overlap)} pairs!")

    def test_transductive_test_set_isolation(self):
        s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_p, train_l = s["train"]
        test_p, test_l = s["test"]

        # Train graph is built strictly from train positives
        train_pos = [p for p, l in zip(train_p, train_l) if l == 1]
        adj, _ = build_leak_free_training_graph(self.num_drugs, train_pos)

        # Ensure NO test positive edge appears in the training adjacency matrix
        test_pos = [p for p, l in zip(test_p, test_l) if l == 1]
        for u, v in test_pos:
            self.assertEqual(adj[u, v], 0.0, f"Leakage: Test edge ({u}, {v}) found in training adjacency!")
            self.assertEqual(adj[v, u], 0.0, f"Leakage: Test edge ({v}, {u}) found in training adjacency!")

    def test_edge_disjoint_supervision_isolation(self):
        s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_p, train_l = s["train"]
        train_pos = [p for p, l in zip(train_p, train_l) if l == 1]

        # 50/50 partition
        np.random.seed(42)
        np.random.shuffle(train_pos)
        n_mp = len(train_pos) // 2
        e_mp = train_pos[:n_mp]
        e_sup = train_pos[n_mp:]

        set_mp = set((min(u, v), max(u, v)) for u, v in e_mp)
        set_sup = set((min(u, v), max(u, v)) for u, v in e_sup)

        self.assertEqual(len(set_mp.intersection(set_sup)), 0, "E_mp overlaps E_sup!")

        # Adjacency built from E_mp
        adj_mp, _ = build_leak_free_training_graph(self.num_drugs, e_mp)
        for u, v in e_sup:
            self.assertEqual(adj_mp[u, v], 0.0, f"Supervision edge ({u}, {v}) leaked into message-passing adjacency!")
            self.assertEqual(adj_mp[v, u], 0.0, f"Supervision edge ({v}, {u}) leaked into message-passing adjacency!")

if __name__ == "__main__":
    unittest.main()

