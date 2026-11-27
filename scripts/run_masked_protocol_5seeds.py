"""
Phase B: Complete 5-Seed Target-Edge-Safe Protocol Execution
Trains GG-MHAN and GAT under the dynamic query-edge masked protocol across all 5 seeds:
42, 123, 999, 2026, 3407.
"""

import os
import sys
import json
import csv
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from scripts.remediation_target_edge_experiment import train_and_eval_protocol


def main():
    device = torch.device("cpu")
    out_dir = os.path.join(PROJECT_ROOT, "results", "v5_remediation", "target_edge_masking")
    os.makedirs(out_dir, exist_ok=True)

    seeds = [42, 123, 999, 2026, 3407]
    models = ["ggmhan", "gat"]

    all_results = []

    for m in models:
        for s in seeds:
            json_file = os.path.join(out_dir, f"{m}_masked_s{s}.json")
            if os.path.exists(json_file):
                print(f"Loading existing {json_file}")
                with open(json_file, "r") as f:
                    res = json.load(f)
            else:
                res = train_and_eval_protocol("masked", m, seed=s, device=device)
                with open(json_file, "w") as f:
                    json.dump(res, f, indent=2)
            all_results.append(res)

    # Summary table
    csv_path = os.path.join(out_dir, "masked_protocol_5seeds_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "model", "protocol", "seed", "best_epoch", "train_loss_best",
            "train_auroc_best", "val_auroc_best", "test_auroc", "test_auprc",
            "test_f1", "test_accuracy", "test_brier", "generalization_gap"
        ])
        writer.writeheader()
        for r in all_results:
            row = {k: v for k, v in r.items() if k != "history"}
            writer.writerow(row)

    print(f"\nSaved 5-seed masked protocol summary to {csv_path}")

    # Compute mean and std for GG-MHAN and GAT
    for m in models:
        sub = [r for r in all_results if r["model"] == m]
        aurocs = [r["test_auroc"] for r in sub]
        auprcs = [r["test_auprc"] for r in sub]
        f1s = [r["test_f1"] for r in sub]
        print(f"\n--- {m.upper()} MASKED PROTOCOL (5 SEEDS) ---")
        print(f"AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs, ddof=1):.4f}")
        print(f"AUPRC: {np.mean(auprcs):.4f} ± {np.std(auprcs, ddof=1):.4f}")
        print(f"F1:    {np.mean(f1s):.4f} ± {np.std(f1s, ddof=1):.4f}")


if __name__ == "__main__":
    main()
