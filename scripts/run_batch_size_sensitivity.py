"""
Script: run_batch_size_sensitivity.py
Executes Task D1: Verifies batch-dependence of the Dynamic Query-Edge Masking protocol.
Evaluates batch sizes: 512, 256, 64, and a bounded diagnostic for batch size 1.
Frozen seed: 42.

Outputs:
- results/v5_final_protocol/batch_size_sensitivity.csv
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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

def evaluate(model, data_loader, mol_feats, adj_t, device):
    model.eval()
    y_preds, y_trues = [], []
    with torch.no_grad():
        h = model.encode_graph(mol_feats, adj_t)
        for bu, bv, by in data_loader:
            bu, bv = bu.to(device), bv.to(device)
            bias_zero = torch.zeros(len(bu), 4, device=device)
            logits = model.forward_pairwise_from_embeds(h[bu], h[bv], bias_zero)
            probs = torch.sigmoid(logits).cpu().numpy()
            y_preds.extend(probs)
            y_trues.extend(by.numpy())
    y_trues = np.array(y_trues)
    y_preds = np.array(y_preds)
    auroc = float(roc_auc_score(y_trues, y_preds))
    auprc = float(average_precision_score(y_trues, y_preds))
    acc = float(accuracy_score(y_trues, (y_preds >= 0.5).astype(int)))
    f1 = float(f1_score(y_trues, (y_preds >= 0.5).astype(int), zero_division=0))
    return auroc, auprc, acc, f1

def run_experiment_batch_size(batch_size: int, is_bounded: bool = False, max_batches: int = 200, seed: int = 42, max_epochs: int = 20, patience: int = 5):
    print(f"\n=======================================================")
    print(f"RUNNING BATCH SIZE SENSITIVITY: B={batch_size} (bounded={is_bounded})")
    print(f"=======================================================")

    device = torch.device("cpu")
    np.random.seed(seed)
    torch.manual_seed(seed)

    processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
    mol_feats = torch.from_numpy(np.load(os.path.join(processed_dir, "molecular_features.npy"))).float().to(device)
    num_drugs = mol_feats.shape[0]

    df = pd.read_csv(os.path.join(processed_dir, "interaction_pairs.csv"))
    pairs = list(zip(df["drug_u"].astype(int), df["drug_v"].astype(int)))
    labels = df["label"].astype(int).tolist()

    s = pair_disjoint_split(pairs, labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
    train_p, train_l = s["train"]
    val_p, val_l = s["val"]
    test_p, test_l = s["test"]

    train_pos_p = [p for p, l in zip(train_p, train_l) if l == 1]
    adj_np, _ = build_leak_free_training_graph(num_drugs, train_pos_p)
    base_adj_t = torch.from_numpy(adj_np).float().to(device)

    train_ds = DDIPairDataset(train_p, train_l)
    val_ds = DDIPairDataset(val_p, val_l)
    test_ds = DDIPairDataset(test_p, test_l)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    in_dim = mol_feats.shape[1]
    model = GGMHANv3(in_dim=in_dim, hidden_dim=256, embed_dim=128, num_heads=4, bias_dim=4, num_gnn_layers=2, dropout=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auroc = -1.0
    best_state = None
    patience_cnt = 0
    t0 = time.time()
    
    total_training_steps = 0
    epochs_run = 0

    if is_bounded:
        # Bounded diagnostic for batch_size=1
        model.train()
        step_times = []
        batch_losses = []
        batch_trues, batch_preds = [], []

        for b_idx, (bu, bv, by) in enumerate(train_loader):
            if b_idx >= max_batches:
                break
            tb0 = time.time()
            bu, bv, by = bu.to(device), bv.to(device), by.to(device)
            optimizer.zero_grad()

            curr_adj = base_adj_t.clone()
            if by.item() == 1.0:
                curr_adj[bu, bv] = 0.0
                curr_adj[bv, bu] = 0.0

            h = model.encode_graph(mol_feats, curr_adj)
            bias_zero = torch.zeros(1, 4, device=device)
            logits = model.forward_pairwise_from_embeds(h[bu], h[bv], bias_zero)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tb1 = time.time()

            step_times.append(tb1 - tb0)
            batch_losses.append(loss.item())
            batch_trues.append(by.item())
            batch_preds.append(torch.sigmoid(logits).item())

        total_time = time.time() - t0
        avg_step_ms = float(np.mean(step_times) * 1000)
        proj_epoch_sec = float(avg_step_ms * len(train_p) / 1000.0)
        proj_20ep_hours = float(proj_epoch_sec * 20 / 3600.0)

        # Evaluate diagnostic model on test set
        test_auroc, test_auprc, test_acc, test_f1 = evaluate(model, test_loader, mol_feats, base_adj_t, device)
        val_auroc, val_auprc, val_acc, val_f1 = evaluate(model, val_loader, mol_feats, base_adj_t, device)

        return {
            "batch_size": batch_size,
            "is_bounded_diagnostic": True,
            "batches_executed": max_batches,
            "train_epochs_completed": 0.01,
            "avg_step_ms": avg_step_ms,
            "projected_epoch_runtime_sec": proj_epoch_sec,
            "projected_20epoch_runtime_hours": proj_20ep_hours,
            "actual_runtime_sec": total_time,
            "train_auroc": float(roc_auc_score(batch_trues, batch_preds)) if len(set(batch_trues)) > 1 else np.nan,
            "val_auroc": val_auroc,
            "val_auprc": val_auprc,
            "test_auroc": test_auroc,
            "test_auprc": test_auprc,
            "test_accuracy": test_acc,
            "test_f1": test_f1,
            "generalization_gap": float(val_auroc - test_auroc)
        }

    # Full training for B=64, 256, 512
    for ep in range(1, max_epochs + 1):
        epochs_run = ep
        model.train()
        train_preds, train_trues = [], []

        for bu, bv, by in train_loader:
            bu, bv, by = bu.to(device), bv.to(device), by.to(device)
            optimizer.zero_grad()

            curr_adj = base_adj_t.clone()
            pos_mask = (by == 1.0)
            u_pos = bu[pos_mask]
            v_pos = bv[pos_mask]
            curr_adj[u_pos, v_pos] = 0.0
            curr_adj[v_pos, u_pos] = 0.0

            h = model.encode_graph(mol_feats, curr_adj)
            bias_zero = torch.zeros(len(bu), 4, device=device)
            logits = model.forward_pairwise_from_embeds(h[bu], h[bv], bias_zero)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_training_steps += 1

            with torch.no_grad():
                train_preds.extend(torch.sigmoid(logits).cpu().numpy())
                train_trues.extend(by.cpu().numpy())

        train_auroc = float(roc_auc_score(train_trues, train_preds))

        # Validation
        val_auroc, val_auprc, val_acc, val_f1 = evaluate(model, val_loader, mol_feats, base_adj_t, device)
        print(f"B={batch_size} | Epoch {ep:02d} | Train AUROC: {train_auroc:.4f} | Val AUROC: {val_auroc:.4f}")

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_train_auroc = train_auroc
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"Early stopping at epoch {ep}")
                break

    total_time = time.time() - t0
    model.load_state_dict(best_state)
    test_auroc, test_auprc, test_acc, test_f1 = evaluate(model, test_loader, mol_feats, base_adj_t, device)

    return {
        "batch_size": batch_size,
        "is_bounded_diagnostic": False,
        "batches_executed": total_training_steps,
        "train_epochs_completed": epochs_run,
        "avg_step_ms": (total_time / total_training_steps) * 1000.0,
        "projected_epoch_runtime_sec": total_time / epochs_run,
        "projected_20epoch_runtime_hours": (total_time / epochs_run) * 20 / 3600.0,
        "actual_runtime_sec": total_time,
        "train_auroc": best_train_auroc,
        "val_auroc": best_val_auroc,
        "val_auprc": val_auprc,
        "test_auroc": test_auroc,
        "test_auprc": test_auprc,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
        "generalization_gap": float(best_train_auroc - test_auroc)
    }

def main():
    out_dir = os.path.join(PROJECT_ROOT, "results", "v5_final_protocol")
    os.makedirs(out_dir, exist_ok=True)

    results = []
    # Test batch sizes: 512, 256, 64
    for b in [512, 256, 64]:
        res = run_experiment_batch_size(batch_size=b, is_bounded=False)
        results.append(res)

    # Bounded diagnostic for batch_size=1 (200 batches)
    res_b1 = run_experiment_batch_size(batch_size=1, is_bounded=True, max_batches=200)
    results.append(res_b1)

    df_res = pd.DataFrame(results)
    out_csv = os.path.join(out_dir, "batch_size_sensitivity.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved batch size sensitivity results to {out_csv}")
    print(df_res[["batch_size", "is_bounded_diagnostic", "train_auroc", "val_auroc", "test_auroc", "test_auprc", "actual_runtime_sec", "generalization_gap"]])

if __name__ == "__main__":
    main()

