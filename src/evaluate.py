"""
Unified evaluation CLI and publication plot generator.
Evaluates all trained checkpoints on the test set,
computes comparative metrics, generates ROC & PR curves,
and produces LaTeX & Markdown tables for the research paper.
"""

import os
import argparse
import yaml
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc
from torch.utils.data import DataLoader

from .data.dataset import PairwiseDDIDataset
from .data.splitters import random_pair_split
from .models.baselines.mlp import BaselineMLP
from .models.baselines.gat import BaselineGAT
from .models.proposed.gg_mhan import GGMHAN
from .evaluation.metrics import compute_binary_metrics


def evaluate_model_checkpoint(model, checkpoint_path, loader, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    all_labels = []
    all_scores = []

    with torch.no_grad():
        for batch in loader:
            feat_u = batch["feat_u"].to(device)
            feat_v = batch["feat_v"].to(device)
            bias_uv = batch.get("bias_uv", None)
            if bias_uv is not None:
                bias_uv = bias_uv.to(device)
            labels = batch["label"].to(device)

            if hasattr(model, "forward_pairwise") and bias_uv is not None:
                logits = model.forward_pairwise(feat_u, feat_v, bias_uv)
            elif bias_uv is not None and "bias_uv" in model.forward.__code__.co_varnames:
                logits = model(feat_u, feat_v, bias_uv)
            else:
                logits = model(feat_u, feat_v)

            scores = torch.sigmoid(logits)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_scores.extend(scores.cpu().numpy().tolist())

    y_true = np.array(all_labels)
    y_scores = np.array(all_scores)
    metrics = compute_binary_metrics(y_true, y_scores)
    return metrics, y_true, y_scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate DDI Models and Generate Publication Figures")
    parser.add_argument("--config", type=str, default="configs/evaluation.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["evaluation"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}...")

    processed_dir = config.get("processed_dir", "data/processed")
    checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
    results_dir = config.get("results_dir", "results")

    os.makedirs(os.path.join(results_dir, "metrics"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "tables"), exist_ok=True)

    # Load data
    mol_features = np.load(os.path.join(processed_dir, "molecular_features.npy"))
    rel_bias = np.load(os.path.join(processed_dir, "relational_bias.npy"))
    df_pairs = pd.read_csv(os.path.join(processed_dir, "interaction_pairs.csv"))

    pairs = list(zip(df_pairs["drug_u"].tolist(), df_pairs["drug_v"].tolist()))
    labels = df_pairs["label"].tolist()

    splits = random_pair_split(pairs, labels, train_ratio=0.8, val_ratio=0.1, seed=config.get("seed", 42))
    test_pairs, test_labels = splits["test"]

    test_dataset = PairwiseDDIDataset(test_pairs, test_labels, mol_features, rel_bias)
    test_loader = DataLoader(test_dataset, batch_size=config.get("batch_size", 64), shuffle=False)

    results_table = []
    roc_dict = {}
    pr_dict = {}

    model_names = config.get("models_to_evaluate", ["baseline_mlp", "baseline_gat", "gg_mhan"])

    for name in model_names:
        ckpt_path = os.path.join(checkpoint_dir, f"{name}_best.pt")
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found for {name}: {ckpt_path}. Skipping.")
            continue

        if name == "baseline_mlp":
            model = BaselineMLP(in_dim=256, hidden_dim=128)
            disp_name = "Baseline MLP (Fingerprint)"
        elif name in ["baseline_gat", "baseline_gnn"]:
            model = BaselineGAT(in_dim=256, hidden_dim=128, out_dim=128, heads=4)
            disp_name = "Baseline GAT (Graph Attention)"
        elif name == "gg_mhan":
            model = GGMHAN(in_dim=256, embed_dim=128, num_heads=4, num_relations=4, bias_dim=5)
            disp_name = "GG-MHAN (Proposed)"
        else:
            continue

        metrics, y_true, y_scores = evaluate_model_checkpoint(model, ckpt_path, test_loader, device)
        results_table.append({
            "Model": disp_name,
            "AUROC": metrics["auroc"],
            "AUPRC": metrics["auprc"],
            "Accuracy": metrics["accuracy"],
            "F1-Score": metrics["f1"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"]
        })

        # Save curves data
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        prec, rec, _ = precision_recall_curve(y_true, y_scores)
        roc_dict[disp_name] = (fpr, tpr, metrics["auroc"])
        pr_dict[disp_name] = (rec, prec, metrics["auprc"])

    if not results_table:
        print("No models evaluated.")
        return

    df_results = pd.DataFrame(results_table)
    print("\n" + "=" * 60)
    print("BENCHMARK EVALUATION RESULTS ON HELD-OUT TEST SET:")
    print(df_results.to_string(index=False))
    print("=" * 60)

    # Save JSON & CSV
    json_path = os.path.join(results_dir, "metrics", "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_table, f, indent=2)

    csv_path = os.path.join(results_dir, "metrics", "benchmark_results.csv")
    df_results.to_csv(csv_path, index=False)

    # Save LaTeX table
    tex_path = os.path.join(results_dir, "tables", "benchmark_results.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(df_results.to_latex(index=False, float_format="%.4f"))

    # Generate Publication Figures
    if config.get("generate_plots", True):
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        
        # 1. ROC Curves
        plt.figure(figsize=(7, 6))
        for disp_name, (fpr, tpr, auroc) in roc_dict.items():
            plt.plot(fpr, tpr, lw=2, label=f"{disp_name} (AUC = {auroc:.4f})")
        plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
        plt.ylabel("True Positive Rate (Sensitivity)", fontsize=12)
        plt.title("Receiver Operating Characteristic (ROC) Comparison", fontsize=14, fontweight="bold")
        plt.legend(loc="lower right", frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, "figures", "roc_curves.png"), dpi=300)
        plt.close()

        # 2. Precision-Recall Curves
        plt.figure(figsize=(7, 6))
        for disp_name, (rec, prec, auprc) in pr_dict.items():
            plt.plot(rec, prec, lw=2, label=f"{disp_name} (AUPRC = {auprc:.4f})")
        plt.xlabel("Recall", fontsize=12)
        plt.ylabel("Precision", fontsize=12)
        plt.title("Precision-Recall (PR) Curves Comparison", fontsize=14, fontweight="bold")
        plt.legend(loc="lower left", frameon=True)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, "figures", "pr_curves.png"), dpi=300)
        plt.close()

        # 3. Bar Chart Comparison
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(df_results))
        width = 0.2
        ax.bar(x - width, df_results["AUROC"], width, label="AUROC", color="#1f77b4")
        ax.bar(x, df_results["AUPRC"], width, label="AUPRC", color="#ff7f0e")
        ax.bar(x + width, df_results["F1-Score"], width, label="F1-Score", color="#2ca02c")
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Performance Comparison Across Architectures", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(df_results["Model"], rotation=15, ha="right", fontsize=10)
        ax.set_ylim([0.4, 1.05])
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, "figures", "model_comparison.png"), dpi=300)
        plt.close()

        print(f"Publication figures saved in {os.path.join(results_dir, 'figures')}.")


if __name__ == "__main__":
    main()

