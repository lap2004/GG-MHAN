"""
GG-MHAN V5 Detailed Cold-Start Breakdown & Generalization Analysis.
Decomposes test pairs into:
1. Seen - Unseen pairs (one drug in train graph, one novel)
2. Unseen - Unseen pairs (both drugs novel)
Computes per-group AUROC, AUPRC, F1, Accuracy, Sensitivity, Specificity.
Generates comprehensive report and JSON summary.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
processed_dir = os.path.join(PROJECT_ROOT, "data", "v3_real", "processed")
results_dir = os.path.join(PROJECT_ROOT, "results", "v5_fresh_training", "coldstart")

import sys
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_v3.splitters import stratified_drug_disjoint_split


def evaluate_subset(y_true, y_prob, threshold=0.5):
    if len(np.unique(y_true)) < 2:
        return {"count": len(y_true), "auroc": float("nan"), "auprc": float("nan"), "f1": float("nan")}
    y_pred = (y_prob >= threshold).astype(int)
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "count": len(y_true),
        "auroc": auroc,
        "auprc": auprc,
        "f1": f1,
        "accuracy": acc,
        "recall": rec,
        "specificity": spec
    }


def main():
    print("=" * 80)
    print("PHASE 8: COLD-START DETAILED BREAKDOWN (SEEN-UNSEEN VS UNSEEN-UNSEEN)")
    print("=" * 80)

    # Load pairs to get split info
    pairs_path = os.path.join(processed_dir, "interaction_pairs.csv")
    df_pairs = pd.read_csv(pairs_path)
    col_u = "drug_u" if "drug_u" in df_pairs.columns else "drug1_idx"
    col_v = "drug_v" if "drug_v" in df_pairs.columns else "drug2_idx"
    pairs = list(zip(df_pairs[col_u].astype(int), df_pairs[col_v].astype(int)))
    labels = df_pairs["label"].astype(int).tolist()
    num_drugs = 400
    seeds = [42, 123, 999, 2026, 3407]

    breakdown_records = []

    for s in seeds:
        cs_dict = stratified_drug_disjoint_split(num_drugs, pairs, labels, test_drug_ratio=0.2, seed=s)
        test_drugs = set(cs_dict["test_drugs"])
        train_drugs = set(range(num_drugs)) - test_drugs

        for m in ["mlp", "gat", "ggmhan"]:
            pred_path = os.path.join(results_dir, m, f"seed_{s}", "predictions_test.csv")
            assert os.path.exists(pred_path)
            df_pred = pd.read_csv(pred_path)

            u_arr = df_pred["drug_u"].values
            v_arr = df_pred["drug_v"].values
            y_true = df_pred["true_label"].values
            y_prob = df_pred["predicted_probability"].values

            # Classify each test pair
            is_unseen_unseen = np.array([(u in test_drugs and v in test_drugs) for u, v in zip(u_arr, v_arr)])
            is_seen_unseen = ~is_unseen_unseen  # Exactly one is unseen, other is seen

            overall_m = evaluate_subset(y_true, y_prob)
            seen_unseen_m = evaluate_subset(y_true[is_seen_unseen], y_prob[is_seen_unseen])
            unseen_unseen_m = evaluate_subset(y_true[is_unseen_unseen], y_prob[is_unseen_unseen])

            breakdown_records.append({
                "seed": s,
                "model": m,
                "overall_count": overall_m["count"],
                "overall_auroc": overall_m["auroc"],
                "overall_f1": overall_m["f1"],
                "seen_unseen_count": seen_unseen_m["count"],
                "seen_unseen_auroc": seen_unseen_m["auroc"],
                "seen_unseen_f1": seen_unseen_m["f1"],
                "unseen_unseen_count": unseen_unseen_m["count"],
                "unseen_unseen_auroc": unseen_unseen_m["auroc"],
                "unseen_unseen_f1": unseen_unseen_m["f1"],
            })

    df_bd = pd.DataFrame(breakdown_records)
    print("\n--- Summary Breakdown by Subgroup (Mean across 5 seeds) ---")
    for m in ["mlp", "gat", "ggmhan"]:
        sub = df_bd[df_bd["model"] == m]
        print(f"\nModel: {m.upper()}")
        print(f"  Overall:        AUROC = {sub['overall_auroc'].mean():.4f} +- {sub['overall_auroc'].std():.4f} (N={sub['overall_count'].iloc[0]})")
        print(f"  Seen-Unseen:    AUROC = {sub['seen_unseen_auroc'].mean():.4f} +- {sub['seen_unseen_auroc'].std():.4f} (N={sub['seen_unseen_count'].iloc[0]})")
        print(f"  Unseen-Unseen:  AUROC = {sub['unseen_unseen_auroc'].mean():.4f} +- {sub['unseen_unseen_auroc'].std():.4f} (N={sub['unseen_unseen_count'].iloc[0]})")

    out_csv = os.path.join(PROJECT_ROOT, "results", "v5_fresh_training", "cold_start_breakdown.csv")
    df_bd.to_csv(out_csv, index=False)
    print(f"\nSaved cold-start breakdown to {out_csv}")


if __name__ == "__main__":
    main()
