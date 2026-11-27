"""
Phase C: Valid Label-Permutation Experiment
Trains models on permuted training labels with reconstructed graphs,
and evaluates on original unpermuted held-out test labels.
"""

import os
import sys
import json
import csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.splitters import pair_disjoint_split
from src.data_v3.graph_builder import build_leak_free_training_graph
from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3
from src.models.v3.baselines.mlp import BaselineMLPv3


class DDIPairDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs = pairs
        self.labels = labels

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        u, v = self.pairs[idx]
        return int(u), int(v), float(self.labels[idx])


def run_permutation_trial(model_name: str, perm_seed: int, epochs: int = 10, batch_size: int = 512, device: torch.device = torch.device("cpu")):
    print(f"\n--- Running Label Permutation: Model={model_name.upper()} | Permutation Seed={perm_seed} ---")

    # Load data
    processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
    features_path = os.path.join(processed_dir, "molecular_features.npy")
    pairs_path = os.path.join(processed_dir, "interaction_pairs.csv")

    mol_feats = torch.from_numpy(np.load(features_path)).float().to(device)
    num_drugs = mol_feats.shape[0]

    df_pairs = pd.read_csv(pairs_path)
    col_u = "drug_u" if "drug_u" in df_pairs.columns else "drug1_idx"
    col_v = "drug_v" if "drug_v" in df_pairs.columns else "drug2_idx"
    pairs = list(zip(df_pairs[col_u].astype(int), df_pairs[col_v].astype(int)))
    labels = df_pairs["label"].astype(int).tolist()

    # Freeze split with seed 42
    s = pair_disjoint_split(pairs, labels, train_ratio=0.8, val_ratio=0.1, seed=42)
    train_p, train_l = s["train"]
    val_p, val_l = s["val"]
    test_p, test_l = s["test"]

    # Permute training labels
    rng = np.random.RandomState(perm_seed)
    perm_train_l = rng.permutation(train_l).tolist()

    # Rebuild graph strictly from permuted positive training pairs!
    perm_train_pos = [p for p, l in zip(train_p, perm_train_l) if l == 1]
    adj_np, _ = build_leak_free_training_graph(num_drugs, perm_train_pos)
    adj_t = torch.from_numpy(adj_np).float().to(device)

    train_ds = DDIPairDataset(train_p, perm_train_l)
    val_ds = DDIPairDataset(val_p, val_l)  # Original ground truth
    test_ds = DDIPairDataset(test_p, test_l)  # Original ground truth

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    torch.manual_seed(perm_seed)
    in_dim = mol_feats.shape[1]
    if model_name == "mlp":
        model = BaselineMLPv3(in_dim=in_dim, hidden_dim=256, dropout=0.2).to(device)
    elif model_name == "ggmhan":
        model = GGMHANv3(in_dim=in_dim, hidden_dim=256, embed_dim=128, num_heads=4, bias_dim=4, num_gnn_layers=2, dropout=0.1).to(device)
    else:
        raise ValueError(model_name)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for bu, bv, by in train_loader:
            bu, bv, by = bu.to(device), bv.to(device), by.to(device)
            optimizer.zero_grad()
            if model_name == "mlp":
                logits = model(mol_feats[bu], mol_feats[bv])
            elif model_name == "ggmhan":
                h = model.encode_graph(mol_feats, adj_t)
                bias_zero = torch.zeros(len(bu), 4, device=device)
                logits = model.forward_pairwise_from_embeds(h[bu], h[bv], bias_zero)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        print(f"Epoch {ep:02d} | Train Loss (Permuted): {np.mean(losses):.4f}")

    # Evaluate on true test set
    model.eval()
    test_preds, test_trues = [], []
    with torch.no_grad():
        if model_name == "ggmhan":
            h_test = model.encode_graph(mol_feats, adj_t)

        for bu, bv, by in test_loader:
            bu, bv = bu.to(device), bv.to(device)
            if model_name == "mlp":
                probs = torch.sigmoid(model(mol_feats[bu], mol_feats[bv])).cpu().numpy()
            elif model_name == "ggmhan":
                bias_zero = torch.zeros(len(bu), 4, device=device)
                probs = torch.sigmoid(model.forward_pairwise_from_embeds(h_test[bu], h_test[bv], bias_zero)).cpu().numpy()
            test_preds.extend(probs)
            test_trues.extend(by.numpy())

    y_true = np.array(test_trues)
    y_prob = np.array(test_preds)
    test_auroc = float(roc_auc_score(y_true, y_prob))
    test_auprc = float(average_precision_score(y_true, y_prob))
    test_acc = float(accuracy_score(y_true, (y_prob >= 0.5).astype(int)))

    print(f"Permuted Training Results -> Test AUROC: {test_auroc:.4f} | Test AUPRC: {test_auprc:.4f} | Test Acc: {test_acc:.4f}")

    return {
        "model": model_name,
        "perm_seed": perm_seed,
        "epochs": epochs,
        "test_auroc": test_auroc,
        "test_auprc": test_auprc,
        "test_accuracy": test_acc
    }


def main():
    out_dir = os.path.join(PROJECT_ROOT, "results", "v5_remediation", "label_permutation")
    os.makedirs(out_dir, exist_ok=True)

    seeds = [101, 202, 303]
    models = ["mlp", "ggmhan"]
    results = []

    for m in models:
        for s in seeds:
            res = run_permutation_trial(m, s, epochs=10)
            results.append(res)

    df_res = pd.DataFrame(results)
    csv_path = os.path.join(out_dir, "label_permutation_results.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\nSaved permutation results to {csv_path}")


if __name__ == "__main__":
    main()
