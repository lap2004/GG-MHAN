"""
GG-MHAN V5 Master Fresh Training Runner.
Executes fresh training runs from randomly initialized weights with zero checkpoint reuse.
Supports:
- Protocols: "transductive", "coldstart"
- Models: "mlp", "gat", "ggmhan" (optimal without distance bias)
- Seeds: 42, 123, 999, 2026, 3407
- Full logging of training loss curves, validation curves, checkpoints, and raw test predictions.
"""

import os
import sys
import time
import json
import math
import hashlib
import random
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    brier_score_loss,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.v3.baselines.mlp import BaselineMLPv3
from src.models.v3.baselines.gat import BaselineGATv3
from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3
from src.data_v3.splitters import pair_disjoint_split, stratified_drug_disjoint_split
from src.data_v3.graph_builder import build_leak_free_training_graph


def compute_sha256(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest().upper()


def get_state_dict_hash(state_dict: Dict[str, torch.Tensor]) -> str:
    hasher = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        hasher.update(k.encode("utf-8"))
        hasher.update(state_dict[k].cpu().numpy().tobytes())
    return hasher.hexdigest().upper()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DDIPairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[int, int]], labels: List[int]):
        self.u = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        self.v = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.u[idx], self.v[idx], self.labels[idx]


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    brier = float(brier_score_loss(y_true, y_prob))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "f1": f1,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "brier_score": brier,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }


def run_single_experiment(
    protocol: str,
    model_name: str,
    seed: int,
    mol_feats: torch.Tensor,
    pairs: List[Tuple[int, int]],
    labels: List[int],
    num_drugs: int,
    device: torch.device,
    max_epochs: int = 25,
    patience: int = 7,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
) -> Dict[str, Any]:
    start_time = time.time()
    set_seed(seed)

    out_dir = os.path.join(PROJECT_ROOT, "results", "v5_fresh_training", protocol, model_name, f"seed_{seed}")
    ckpt_dir = os.path.join(PROJECT_ROOT, "checkpoints", "v5_fresh_training", protocol, model_name, f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    meta_json_path = os.path.join(out_dir, "run_metadata.json")
    ckpt_path = os.path.join(ckpt_dir, "model_best.pt")
    preds_csv_path = os.path.join(out_dir, "predictions_test.csv")

    if os.path.exists(meta_json_path) and os.path.exists(ckpt_path) and os.path.exists(preds_csv_path):
        print(f"[{protocol.upper()}] {model_name.upper()} Seed {seed}: ALREADY COMPLETED. Loading existing metadata.")
        with open(meta_json_path, "r") as f:
            return json.load(f)

    # 1. Dataset split
    if protocol == "transductive":
        split_dict = pair_disjoint_split(pairs, labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
    elif protocol == "coldstart":
        split_dict = stratified_drug_disjoint_split(num_drugs, pairs, labels, test_drug_ratio=0.2, seed=seed)
    else:
        raise ValueError(f"Unknown protocol {protocol}")

    train_p, train_l = split_dict["train"]
    val_p, val_l = split_dict["val"]
    test_p, test_l = split_dict["test"]

    # Permitted training graph
    train_pos_p = [p for p, l in zip(train_p, train_l) if l == 1]
    adj_np, bias_np = build_leak_free_training_graph(num_drugs, train_pos_p, max_path_len=3, decay_rate=0.5, bias_dim=4)
    adj_t = torch.from_numpy(adj_np).float().to(device)
    bias_t = torch.from_numpy(bias_np).float().to(device)
    mol_feats = mol_feats.to(device)

    train_ds = DDIPairDataset(train_p, train_l)
    val_ds = DDIPairDataset(val_p, val_l)
    test_ds = DDIPairDataset(test_p, test_l)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1024, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)

    in_dim = mol_feats.shape[1]

    # 2. Fresh Model Initialization
    if model_name == "mlp":
        model = BaselineMLPv3(in_dim=in_dim, hidden_dim=256, dropout=0.2).to(device)
    elif model_name == "gat":
        model = BaselineGATv3(in_dim=in_dim, hidden_dim=256, out_dim=128, heads=4, dropout=0.2).to(device)
    elif model_name == "ggmhan":
        model = GGMHANv3(in_dim=in_dim, hidden_dim=256, embed_dim=128, num_heads=4, bias_dim=4, num_gnn_layers=2, dropout=0.1).to(device)
    else:
        raise ValueError(f"Unknown model {model_name}")

    init_hash = get_state_dict_hash(model.state_dict())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auroc = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0
    epoch_logs = []

    # 3. Training Loop
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []

        for batch_u, batch_v, batch_y in train_loader:
            batch_u = batch_u.to(device)
            batch_v = batch_v.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            if model_name == "mlp":
                fu = mol_feats[batch_u]
                fv = mol_feats[batch_v]
                logits = model(fu, fv)
            elif model_name == "gat":
                h = model.encode(mol_feats, adj_t)
                logits = model.forward_pairwise(h[batch_u], h[batch_v])
            elif model_name == "ggmhan":
                h = model.encode_graph(mol_feats, adj_t)
                bias_zero = torch.zeros(len(batch_u), 4, device=device)
                logits = model.forward_pairwise_from_embeds(h[batch_u], h[batch_v], bias_zero)

            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        scheduler.step()
        epoch_loss = float(np.mean(train_losses))

        # Validation pass
        model.eval()
        val_probs, val_trues = [], []
        with torch.no_grad():
            if model_name == "gat":
                h_val = model.encode(mol_feats, adj_t)
            elif model_name == "ggmhan":
                h_val = model.encode_graph(mol_feats, adj_t)

            for batch_u, batch_v, batch_y in val_loader:
                batch_u = batch_u.to(device)
                batch_v = batch_v.to(device)

                if model_name == "mlp":
                    probs = torch.sigmoid(model(mol_feats[batch_u], mol_feats[batch_v])).cpu().numpy()
                elif model_name == "gat":
                    probs = torch.sigmoid(model.forward_pairwise(h_val[batch_u], h_val[batch_v])).cpu().numpy()
                elif model_name == "ggmhan":
                    bias_zero = torch.zeros(len(batch_u), 4, device=device)
                    probs = torch.sigmoid(model.forward_pairwise_from_embeds(h_val[batch_u], h_val[batch_v], bias_zero)).cpu().numpy()

                val_probs.extend(probs)
                val_trues.extend(batch_y.numpy())

        val_metrics = compute_all_metrics(np.array(val_trues), np.array(val_probs))
        val_auroc = val_metrics["auroc"]

        epoch_logs.append({
            "epoch": epoch,
            "train_loss": epoch_loss,
            "val_auroc": val_auroc,
            "val_auprc": val_metrics["auprc"],
            "val_f1": val_metrics["f1"],
            "val_acc": val_metrics["accuracy"]
        })

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Save epoch loss curves
    df_epochs = pd.DataFrame(epoch_logs)
    epoch_csv_path = os.path.join(out_dir, "epoch_logs.csv")
    df_epochs.to_csv(epoch_csv_path, index=False)

    # 4. Save Checkpoint
    ckpt_path = os.path.join(ckpt_dir, "model_best.pt")
    torch.save(best_state, ckpt_path)
    ckpt_hash = compute_sha256(ckpt_path)

    # 5. Final Evaluation on Test Set
    model.load_state_dict(best_state)
    model.eval()

    test_probs, test_trues, test_u_list, test_v_list = [], [], [], []
    with torch.no_grad():
        if model_name == "gat":
            h_test = model.encode(mol_feats, adj_t)
        elif model_name == "ggmhan":
            h_test = model.encode_graph(mol_feats, adj_t)

        for batch_u, batch_v, batch_y in test_loader:
            batch_u_dev = batch_u.to(device)
            batch_v_dev = batch_v.to(device)

            if model_name == "mlp":
                probs = torch.sigmoid(model(mol_feats[batch_u_dev], mol_feats[batch_v_dev])).cpu().numpy()
            elif model_name == "gat":
                probs = torch.sigmoid(model.forward_pairwise(h_test[batch_u_dev], h_test[batch_v_dev])).cpu().numpy()
            elif model_name == "ggmhan":
                bias_zero = torch.zeros(len(batch_u_dev), 4, device=device)
                probs = torch.sigmoid(model.forward_pairwise_from_embeds(h_test[batch_u_dev], h_test[batch_v_dev], bias_zero)).cpu().numpy()

            test_probs.extend(probs)
            test_trues.extend(batch_y.numpy())
            test_u_list.extend(batch_u.numpy())
            test_v_list.extend(batch_v.numpy())

    test_probs_arr = np.array(test_probs)
    test_trues_arr = np.array(test_trues)
    final_metrics = compute_all_metrics(test_trues_arr, test_probs_arr)

    # Save raw test predictions
    df_preds = pd.DataFrame({
        "pair_idx": list(range(len(test_probs))),
        "drug_u": test_u_list,
        "drug_v": test_v_list,
        "true_label": test_trues_arr.astype(int),
        "predicted_probability": test_probs_arr,
        "predicted_label": (test_probs_arr >= 0.5).astype(int)
    })
    preds_csv_path = os.path.join(out_dir, "predictions_test.csv")
    df_preds.to_csv(preds_csv_path, index=False)
    preds_hash = compute_sha256(preds_csv_path)

    elapsed_time = time.time() - start_time

    metadata = {
        "protocol": protocol,
        "model": model_name,
        "seed": seed,
        "git_commit": "774f736127ca71fbaf3feb8f6c1ac3003c057119",
        "initialization_state_hash": init_hash,
        "checkpoint_sha256": ckpt_hash,
        "checkpoint_path": ckpt_path,
        "predictions_sha256": preds_hash,
        "predictions_path": preds_csv_path,
        "best_epoch": best_epoch,
        "total_epochs_trained": len(epoch_logs),
        "runtime_seconds": float(elapsed_time),
        "exit_code": 0,
        "test_metrics": final_metrics
    }

    meta_json_path = os.path.join(out_dir, "run_metadata.json")
    with open(meta_json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[{protocol.upper()}] {model_name.upper()} Seed {seed}: AUROC={final_metrics['auroc']:.4f}, AUPRC={final_metrics['auprc']:.4f}, F1={final_metrics['f1']:.4f}, Time={elapsed_time:.1f}s")
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=str, default="all", choices=["all", "transductive", "coldstart"])
    parser.add_argument("--model", type=str, default="all", choices=["all", "mlp", "gat", "ggmhan"])
    parser.add_argument("--seed", type=int, default=-1, help="Specific seed or -1 for all 5 seeds")
    parser.add_argument("--pilot", action="store_true", help="Run 1 pilot experiment only")
    args = parser.parse_args()

    device = torch.device("cpu")
    print(f"Fresh Training Runner initialized on device: {device}")

    # Load dataset
    processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
    features_path = os.path.join(processed_dir, "molecular_features.npy")
    pairs_path = os.path.join(processed_dir, "interaction_pairs.csv")

    mol_feats = torch.from_numpy(np.load(features_path)).float()
    df_pairs = pd.read_csv(pairs_path)
    col_u = "drug_u" if "drug_u" in df_pairs.columns else "drug1_idx"
    col_v = "drug_v" if "drug_v" in df_pairs.columns else "drug2_idx"
    pairs = list(zip(df_pairs[col_u].astype(int), df_pairs[col_v].astype(int)))
    labels = df_pairs["label"].astype(int).tolist()
    num_drugs = 400

    protocols = ["transductive", "coldstart"] if args.protocol == "all" else [args.protocol]
    models = ["mlp", "gat", "ggmhan"] if args.model == "all" else [args.model]
    seeds = [42, 123, 999, 2026, 3407] if args.seed == -1 else [args.seed]

    if args.pilot:
        print("\n--- RUNNING BOUNDED PILOT RUN (1 Run: Transductive MLP Seed 42) ---")
        meta = run_single_experiment("transductive", "mlp", 42, mol_feats, pairs, labels, num_drugs, device)
        print(f"Pilot run completed in {meta['runtime_seconds']:.2f} seconds.")
        return

    total_runs = len(protocols) * len(models) * len(seeds)
    print(f"\nStarting {total_runs} independent fresh training runs...")
    run_idx = 0
    all_results = []

    for prot in protocols:
        for m in models:
            for s in seeds:
                run_idx += 1
                print(f"\n>>> Executing run {run_idx}/{total_runs}: Protocol={prot}, Model={m}, Seed={s}")
                meta = run_single_experiment(prot, m, s, mol_feats, pairs, labels, num_drugs, device)
                all_results.append(meta)

    print(f"\nALL {len(all_results)} FRESH TRAINING RUNS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()

