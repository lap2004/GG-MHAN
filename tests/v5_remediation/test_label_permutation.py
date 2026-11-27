"""
Phase C: Unit Test for Valid Trained Label-Permutation Diagnostic
Replaces the invalid untrained label-shuffle test.
Trains an actual model on permuted training labels and verifies performance collapses to chance level (~0.50).
"""

import unittest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.splitters import pair_disjoint_split
from src.data_v3.graph_builder import build_leak_free_training_graph
from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3


class DDIPairDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs = pairs
        self.labels = labels

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        u, v = self.pairs[idx]
        return int(u), int(v), float(self.labels[idx])


class TestValidLabelPermutation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
        features_path = os.path.join(processed_dir, "molecular_features.npy")
        pairs_path = os.path.join(processed_dir, "interaction_pairs.csv")

        import pandas as pd
        cls.mol_feats = torch.from_numpy(np.load(features_path)).float()
        cls.num_drugs = cls.mol_feats.shape[0]

        df_pairs = pd.read_csv(pairs_path)
        col_u = "drug_u" if "drug_u" in df_pairs.columns else "drug1_idx"
        col_v = "drug_v" if "drug_v" in df_pairs.columns else "drug2_idx"
        cls.pairs = list(zip(df_pairs[col_u].astype(int), df_pairs[col_v].astype(int)))
        cls.labels = df_pairs["label"].astype(int).tolist()

    def test_trained_label_permutation_collapses_to_chance(self):
        """
        Diagnostic Test:
        When training labels are randomly permuted and the training graph is rebuilt from permuted labels,
        an actually trained model must NOT learn legitimate signal and must achieve near chance-level AUROC (~0.50)
        on the unmutated ground-truth test split.
        """
        perm_seed = 101
        np.random.seed(perm_seed)
        torch.manual_seed(perm_seed)

        # 1. Split with frozen seed 42
        s = pair_disjoint_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_p, train_l = s["train"]
        test_p, test_l = s["test"]

        # Ensure test labels are unaltered
        original_test_labels = list(test_l)

        # 2. Permute training labels
        rng = np.random.RandomState(perm_seed)
        permuted_train_l = rng.permutation(train_l).tolist()

        # Check prevalence is preserved
        self.assertEqual(sum(permuted_train_l), sum(train_l))

        # 3. Rebuild training graph from permuted labels
        permuted_pos_pairs = [p for p, l in zip(train_p, permuted_train_l) if l == 1]
        adj_np, _ = build_leak_free_training_graph(self.num_drugs, permuted_pos_pairs)
        adj_t = torch.from_numpy(adj_np).float()

        # 4. Initialize model and train for 4 epochs
        train_ds = DDIPairDataset(train_p, permuted_train_l)
        test_ds = DDIPairDataset(test_p, test_l)

        train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

        model = GGMHANv3(
            in_dim=1024,
            hidden_dim=128,
            embed_dim=64,
            num_heads=2,
            bias_dim=4,
            num_gnn_layers=1,
            dropout=0.1
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        for ep in range(3):
            for bu, bv, by in train_loader:
                optimizer.zero_grad()
                h = model.encode_graph(self.mol_feats, adj_t)
                bias_zero = torch.zeros(len(bu), 4)
                logits = model.forward_pairwise_from_embeds(h[bu], h[bv], bias_zero)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

        # 5. Evaluate on true unmutated test split
        model.eval()
        test_probs = []
        with torch.no_grad():
            h_test = model.encode_graph(self.mol_feats, adj_t)
            for bu, bv, by in test_loader:
                bias_zero = torch.zeros(len(bu), 4)
                probs = torch.sigmoid(model.forward_pairwise_from_embeds(h_test[bu], h_test[bv], bias_zero)).numpy()
                test_probs.extend(probs)

        # Confirm test ground truth was unmutated
        self.assertEqual(test_l, original_test_labels)

        # 6. Compute test metrics
        test_auroc = roc_auc_score(test_l, test_probs)
        test_auprc = average_precision_score(test_l, test_probs)

        print(f"\n[Label Permutation Diagnostic] Trained Test AUROC: {test_auroc:.4f} | Test AUPRC: {test_auprc:.4f}")

        # AUROC should be around chance level 0.50 (accounting for finite sample margin [0.45, 0.58])
        # Under NO circumstances should it achieve >= 0.70
        self.assertLess(test_auroc, 0.60, f"Permuted training AUROC is suspiciously high ({test_auroc:.4f})")
        self.assertGreater(test_auroc, 0.40, f"Permuted training AUROC is abnormally low ({test_auroc:.4f})")


if __name__ == "__main__":
    unittest.main()
