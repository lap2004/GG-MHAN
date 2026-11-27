"""
Unit tests asserting zero graph leakage in V3 graph construction.
"""

import os
import sys
import unittest
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.graph_builder import build_leak_free_training_graph


class TestGraphLeakage(unittest.TestCase):
    def setUp(self):
        self.num_drugs = 20
        # Simulated training edges: 0-1, 1-2, 2-3
        self.train_edges = [(0, 1), (1, 2), (2, 3)]
        # Simulated held-out test edge: 0-3
        self.test_edge = (0, 3)

    def test_test_edge_not_in_training_adjacency(self):
        G_adj, G_bias = build_leak_free_training_graph(
            self.num_drugs,
            self.train_edges,
            bias_dim=4
        )
        u, v = self.test_edge
        # Test edge must NOT be in training adjacency
        self.assertEqual(G_adj[u, v], 0.0)
        self.assertEqual(G_adj[v, u], 0.0)

    def test_direct_channels_zero_for_all_pairs(self):
        G_adj, G_bias = build_leak_free_training_graph(
            self.num_drugs,
            self.train_edges,
            bias_dim=4
        )
        # Channels 0..2 must be zero
        for u in range(self.num_drugs):
            for v in range(self.num_drugs):
                self.assertEqual(G_bias[u, v, 0], 0.0)
                self.assertEqual(G_bias[u, v, 1], 0.0)
                self.assertEqual(G_bias[u, v, 2], 0.0)

    def test_multi_hop_shortest_path_distance(self):
        G_adj, G_bias = build_leak_free_training_graph(
            self.num_drugs,
            self.train_edges,
            max_path_len=3,
            decay_rate=0.5,
            bias_dim=4
        )
        # Distance between 0 and 2 is 2 (0-1-2)
        expected_decay_dist2 = float(np.exp(-0.5 * 2))
        self.assertAlmostEqual(G_bias[0, 2, 3], expected_decay_dist2, places=5)

        # Distance between 0 and 1 is 1-hop, but direct 1-hop is masked out!
        # Thus G_bias[0, 1, 3] must be 0.0 to prevent 1-hop link presence leakage!
        self.assertEqual(G_bias[0, 1, 3], 0.0)


if __name__ == "__main__":
    unittest.main()

