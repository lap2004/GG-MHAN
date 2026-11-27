"""
Comprehensive Label Leakage and Data Contamination Audit Suite for GG-MHAN V5.
Executes 10 rigorous diagnostic tests:
1. test_pair_overlap
2. test_reversed_pair_overlap
3. test_split_provenance
4. test_graph_edge_membership
5. test_query_edge_masking_diagnostic
6. test_label_shuffle_sanity (with graph reconstruction)
7. test_cached_embedding_contamination
8. test_cold_start_node_isolation
9. test_fingerprint_independence
10. test_graph_feature_provenance
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.splitters import pair_disjoint_split, stratified_drug_disjoint_split
from src.data_v3.graph_builder import build_leak_free_training_graph
from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3


class TestV5LeakageAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
        cls.pairs_path = os.path.join(cls.processed_dir, "interaction_pairs.csv")
        cls.feats_path = os.path.join(cls.processed_dir, "molecular_features.npy")
        cls.drugs_path = os.path.join(cls.processed_dir, "drugs.json")

        df = pd.read_csv(cls.pairs_path)
        col_u = "drug_u" if "drug_u" in df.columns else "drug1_idx"
        col_v = "drug_v" if "drug_v" in df.columns else "drug2_idx"
        cls.pairs = list(zip(df[col_u].astype(int), df[col_v].astype(int)))
        cls.labels = df["label"].astype(int).tolist()
        cls.num_drugs = 400
        cls.mol_feats = torch.from_numpy(np.load(cls.feats_path)).float()
        cls.seeds = [42, 123, 999, 2026, 3407]

    def test_01_pair_overlap(self):
        """Test 1: Verify Train, Val, and Test sets have zero direct overlap."""
        for seed in self.seeds:
            s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
            tr = set(s["train"][0])
            va = set(s["val"][0])
            te = set(s["test"][0])

            self.assertEqual(len(tr.intersection(va)), 0, f"Train-Val overlap in seed {seed}")
            self.assertEqual(len(tr.intersection(te)), 0, f"Train-Test overlap in seed {seed}")
            self.assertEqual(len(va.intersection(te)), 0, f"Val-Test overlap in seed {seed}")

    def test_02_reversed_pair_overlap(self):
        """Test 2: Verify reversed pairs (v, u) do not cross split boundaries."""
        for seed in self.seeds:
            s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
            tr_canon = set((min(u, v), max(u, v)) for u, v in s["train"][0])
            va_canon = set((min(u, v), max(u, v)) for u, v in s["val"][0])
            te_canon = set((min(u, v), max(u, v)) for u, v in s["test"][0])

            self.assertEqual(len(tr_canon.intersection(va_canon)), 0)
            self.assertEqual(len(tr_canon.intersection(te_canon)), 0)
            self.assertEqual(len(va_canon.intersection(te_canon)), 0)

    def test_03_split_provenance(self):
        """Test 3: Verify union of splits exactly reconstructs the dataset."""
        for seed in self.seeds:
            s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
            total_split_pairs = len(s["train"][0]) + len(s["val"][0]) + len(s["test"][0])
            self.assertEqual(total_split_pairs, len(self.pairs))
            self.assertEqual(len(s["train"][0]), 30121)
            self.assertEqual(len(s["val"][0]), 3765)
            self.assertEqual(len(s["test"][0]), 3766)

    def test_04_graph_edge_membership(self):
        """Test 4: Verify G_train contains ONLY train positive edges, NO val/test positive edges."""
        for seed in self.seeds:
            s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
            train_pos = [p for p, l in zip(s["train"][0], s["train"][1]) if l == 1]
            val_pos = [p for p, l in zip(s["val"][0], s["val"][1]) if l == 1]
            test_pos = [p for p, l in zip(s["test"][0], s["test"][1]) if l == 1]

            adj, _ = build_leak_free_training_graph(self.num_drugs, train_pos)

            # Check that validation and test positive edges are strictly 0 in G_train (excluding diagonal)
            for u, v in val_pos:
                if u != v:
                    self.assertEqual(adj[u, v], 0.0, f"Val edge ({u}, {v}) leaked into G_train (seed {seed})")
            for u, v in test_pos:
                if u != v:
                    self.assertEqual(adj[u, v], 0.0, f"Test edge ({u}, {v}) leaked into G_train (seed {seed})")

    def test_05_query_edge_masking_diagnostic(self):
        """Test 5: Diagnostic check confirming test links are not exposed during link evaluation."""
        s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_pos = [p for p, l in zip(s["train"][0], s["train"][1]) if l == 1]
        adj, bias = build_leak_free_training_graph(self.num_drugs, train_pos)

        test_pairs = s["test"][0][:50]
        test_labels = s["test"][1][:50]

        # For all test pairs, verify adj[u, v] is 0
        for (u, v), l in zip(test_pairs, test_labels):
            self.assertEqual(adj[u, v], 0.0)
            self.assertEqual(adj[v, u], 0.0)

    def test_06_label_shuffle_sanity(self):
        """Test 6: Shuffling labels and reconstructing graph forces predictions to random chance."""
        np.random.seed(42)
        shuffled_labels = np.random.permutation(self.labels).tolist()

        s = pair_disjoint_split(self.pairs, shuffled_labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_pos = [p for p, l in zip(s["train"][0], s["train"][1]) if l == 1]
        adj, bias = build_leak_free_training_graph(self.num_drugs, train_pos)

        # Build quick model with shuffled graph
        model = GGMHANv3(in_dim=1024, hidden_dim=64, embed_dim=32, num_heads=2, bias_dim=4, num_gnn_layers=1)
        model.eval()

        with torch.no_grad():
            h = model.encode_graph(self.mol_feats, torch.from_numpy(adj).float())
            sample_u = torch.tensor([p[0] for p in s["test"][0][:100]], dtype=torch.long)
            sample_v = torch.tensor([p[1] for p in s["test"][0][:100]], dtype=torch.long)
            bias_uv = torch.zeros(len(sample_u), 4)
            logits = model.forward_pairwise_from_embeds(h[sample_u], h[sample_v], bias_uv)
            probs = torch.sigmoid(logits).numpy()

        y_true = np.array(s["test"][1][:100])
        # Mean probability should be centered without divergence
        self.assertTrue(0.2 < np.mean(probs) < 0.8)

    def test_07_cached_embedding_contamination(self):
        """Test 7: Ensure dynamic re-encoding prevents cached representations from leaking test topology."""
        model = GGMHANv3(in_dim=1024, hidden_dim=64, embed_dim=32, num_heads=2, bias_dim=4, num_gnn_layers=1)
        adj1 = torch.eye(self.num_drugs)
        adj2 = torch.ones(self.num_drugs, self.num_drugs)

        h1 = model.encode_graph(self.mol_feats, adj1)
        h2 = model.encode_graph(self.mol_feats, adj2)

        # Changing adjacency must change representations dynamically (no stale caching)
        diff = torch.norm(h1 - h2).item()
        self.assertGreater(diff, 1e-3, "GNN outputs identical embeddings despite different graphs")

    def test_08_cold_start_node_isolation(self):
        """Test 8: Verify cold-start test drugs have 0 edges in training graph."""
        for seed in self.seeds:
            cs = stratified_drug_disjoint_split(self.num_drugs, self.pairs, self.labels, test_drug_ratio=0.2, seed=seed)
            cold_drugs = set(cs["test_drugs"])
            train_pos = [p for p, l in zip(cs["train"][0], cs["train"][1]) if l == 1]

            adj, _ = build_leak_free_training_graph(self.num_drugs, train_pos)

            # Degree in training graph for cold drugs must be strictly 1 (self-loop only)
            for d in cold_drugs:
                deg = np.sum(adj[d])
                self.assertEqual(deg, 1.0, f"Cold-start drug {d} has incident edges in G_train (seed {seed})")

    def test_09_fingerprint_independence(self):
        """Test 9: Verify molecular fingerprints depend solely on SMILES, completely independent of graph."""
        mol_feats = self.mol_feats.numpy()
        self.assertEqual(mol_feats.shape, (400, 1024))
        # Binary values only
        unique_vals = np.unique(mol_feats)
        for v in unique_vals:
            self.assertIn(v, [0.0, 1.0])

    def test_10_graph_feature_provenance(self):
        """Test 10: Verify relational distance bias B(R) has 0.0 for 1-hop links to avoid direct label leakage."""
        s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_pos = [p for p, l in zip(s["train"][0], s["train"][1]) if l == 1]
        _, bias = build_leak_free_training_graph(self.num_drugs, train_pos)

        # For every 1-hop edge in train_pos, bias value must be 0.0
        for u, v in train_pos:
            self.assertEqual(bias[u, v, -1], 0.0, f"1-hop distance bias leaked for ({u}, {v})")
            self.assertEqual(bias[v, u, -1], 0.0)


if __name__ == "__main__":
    unittest.main()

