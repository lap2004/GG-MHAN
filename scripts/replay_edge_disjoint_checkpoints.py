"""
Replay validation for the 15 reproducible edge-disjoint checkpoints.
Loads each of the 15 checkpoints and verifies numerical parity
against the saved predictions_test.csv within float32 tolerance.
"""

import os
import glob
import json
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from torch.utils.data import DataLoader, Dataset

import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.splitters import pair_disjoint_split
from src.data_v3.graph_builder import build_leak_free_training_graph
from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3
from src.models.v3.baselines.gat import BaselineGATv3
from src.models.v3.baselines.mlp import BaselineMLPv3

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CKPT_DIR = os.path.join(PROJECT_ROOT, "checkpoints", "publication_verification", "edge_disjoint")
RES_DIR = os.path.join(PROJECT_ROOT, "results", "publication_verification", "edge_disjoint")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")

class DDIPairDataset(Dataset):
    def __init__(self, pairs, labels):
        self.pairs = pairs
        self.labels = labels

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        u, v = self.pairs[idx]
        return int(u), int(v), float(self.labels[idx])

def get_seed_graph(seed, pairs, labels, num_drugs, mp_fraction=0.5):
    np.random.seed(seed)
    torch.manual_seed(seed)
    s = pair_disjoint_split(pairs, labels, train_ratio=0.8, val_ratio=0.1, seed=seed)
    train_p, train_l = s["train"]
    train_pos = [p for p, l in zip(train_p, train_l) if l == 1]
    np.random.shuffle(train_pos)
    n_mp = int(len(train_pos) * mp_fraction)
    e_mp = train_pos[:n_mp]
    adj_np, _ = build_leak_free_training_graph(num_drugs, e_mp)
    return torch.from_numpy(adj_np).float().to(DEVICE)

def main():
    print("Replaying all 15 edge-disjoint checkpoints...")
    mol_feats = torch.from_numpy(np.load(os.path.join(PROCESSED_DIR, "molecular_features.npy"))).float().to(DEVICE)
    num_drugs = mol_feats.shape[0]
    in_dim = mol_feats.shape[1]

    df_pairs = pd.read_csv(os.path.join(PROCESSED_DIR, "interaction_pairs.csv"))
    pairs = list(zip(df_pairs["drug_u"].astype(int), df_pairs["drug_v"].astype(int)))
    labels = df_pairs["label"].astype(int).tolist()

    models = ["mlp", "gat", "ggmhan"]
    seeds = [42, 123, 999, 2026, 3407]

    records = []

    for seed in seeds:
        adj_mp_t = get_seed_graph(seed, pairs, labels, num_drugs, mp_fraction=0.5)

        for model_name in models:
            ckpt_path = os.path.join(CKPT_DIR, model_name, f"seed_{seed}", "model_best.pt")
            pred_path = os.path.join(RES_DIR, model_name, f"seed_{seed}", "predictions_test.csv")

            assert os.path.exists(ckpt_path), f"Missing {ckpt_path}"
            assert os.path.exists(pred_path), f"Missing {pred_path}"

            orig_df = pd.read_csv(pred_path)
            test_u = orig_df["pair_u"].values
            test_v = orig_df["pair_v"].values
            test_y = orig_df["true_label"].values
            orig_probs = orig_df["predicted_probability"].values

            test_pairs = list(zip(test_u, test_v))
            test_dataset = DDIPairDataset(test_pairs, test_y)
            test_loader = DataLoader(test_dataset, batch_size=1024, shuffle=False)

            # Build model exactly as trained
            if model_name == "mlp":
                model = BaselineMLPv3(in_dim=in_dim, hidden_dim=256, dropout=0.2).to(DEVICE)
            elif model_name == "gat":
                model = BaselineGATv3(in_dim=in_dim, hidden_dim=256, out_dim=128, heads=4, dropout=0.2).to(DEVICE)
            elif model_name == "ggmhan":
                model = GGMHANv3(in_dim=in_dim, hidden_dim=256, embed_dim=128, num_heads=4, bias_dim=4, num_gnn_layers=2, dropout=0.1).to(DEVICE)

            checkpoint = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            y_preds = []
            with torch.no_grad():
                if model_name == "mlp":
                    for bu, bv, by in test_loader:
                        bu, bv = bu.to(DEVICE), bv.to(DEVICE)
                        logits = model(mol_feats[bu], mol_feats[bv])
                        probs = torch.sigmoid(logits).cpu().numpy()
                        y_preds.extend(probs)
                elif model_name == "gat":
                    h = model.encode(mol_feats, adj_mp_t)
                    for bu, bv, by in test_loader:
                        bu, bv = bu.to(DEVICE), bv.to(DEVICE)
                        logits = model.forward_pairwise(h[bu], h[bv])
                        probs = torch.sigmoid(logits).cpu().numpy()
                        y_preds.extend(probs)
                elif model_name == "ggmhan":
                    h = model.encode_graph(mol_feats, adj_mp_t)
                    for bu, bv, by in test_loader:
                        bu, bv = bu.to(DEVICE), bv.to(DEVICE)
                        bias_zero = torch.zeros(len(bu), 4, device=DEVICE)
                        logits = model.forward_pairwise_from_embeds(h[bu], h[bv], bias_zero)
                        probs = torch.sigmoid(logits).cpu().numpy()
                        y_preds.extend(probs)

            replayed_probs = np.array(y_preds)

            max_abs_diff = np.max(np.abs(replayed_probs - orig_probs))
            mean_abs_diff = np.mean(np.abs(replayed_probs - orig_probs))

            auroc = roc_auc_score(test_y, replayed_probs)
            auprc = average_precision_score(test_y, replayed_probs)

            # Tolerance: float32 numerical parity within 1e-4
            parity_pass = max_abs_diff < 1e-4

            records.append({
                "model": model_name,
                "seed": seed,
                "auroc": float(auroc),
                "auprc": float(auprc),
                "max_abs_diff": float(max_abs_diff),
                "mean_abs_diff": float(mean_abs_diff),
                "parity_pass": bool(parity_pass)
            })

            print(f"[{model_name.upper()}-s{seed}] AUROC: {auroc:.4f} | Max Diff: {max_abs_diff:.2e} | Pass: {parity_pass}")

    out_df = pd.DataFrame(records)
    out_csv = os.path.join(RES_DIR, "edge_disjoint_checkpoint_parity.csv")
    out_df.to_csv(out_csv, index=False)
    print(f"\nParity audit saved to {out_csv}")
    assert out_df["parity_pass"].all(), "Parity verification failed for some checkpoints!"
    print("\n>>> ALL 15 EDGE-DISJOINT CHECKPOINTS VERIFIED FOR NUMERICAL PARITY! <<<")

if __name__ == "__main__":
    main()
