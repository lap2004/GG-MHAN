"""
Unified training CLI for DDI models.
Usage:
  python -m src.train --config configs/baseline_mlp.yaml
  python -m src.train --config configs/proposed_model.yaml
"""

import os
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from .data.benchmark_curator import generate_curated_benchmark
from .data.dataset import PairwiseDDIDataset
from .data.splitters import random_pair_split, drug_disjoint_split
from .models.baselines.mlp import BaselineMLP
from .models.baselines.gat import BaselineGAT
from .models.proposed.gg_mhan import GGMHAN
from .training.trainer import DDITrainer


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_or_create_data(processed_dir: str):
    meta_path = os.path.join(processed_dir, "metadata.json")
    if not os.path.exists(meta_path):
        print(f"Generating benchmark in {processed_dir}...")
        generate_curated_benchmark(output_dir=processed_dir)

    # Load artifacts
    mol_features = np.load(os.path.join(processed_dir, "molecular_features.npy"))
    rel_bias = np.load(os.path.join(processed_dir, "relational_bias.npy"))
    df_pairs = pd.read_csv(os.path.join(processed_dir, "interaction_pairs.csv"))

    pairs = list(zip(df_pairs["drug_u"].tolist(), df_pairs["drug_v"].tolist()))
    labels = df_pairs["label"].tolist()
    return mol_features, rel_bias, pairs, labels


def main():
    parser = argparse.ArgumentParser(description="Train DDI Prediction Models")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Global seed
    seed = config.get("data", {}).get("seed", 42)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing on device: {device}")

    # Load data
    processed_dir = config.get("data", {}).get("processed_dir", "data/processed")
    mol_features, rel_bias, pairs, labels = load_or_create_data(processed_dir)

    # Split
    split_type = config.get("data", {}).get("split_type", "random_pair")
    train_ratio = config.get("data", {}).get("train_ratio", 0.8)
    val_ratio = config.get("data", {}).get("val_ratio", 0.1)

    if split_type == "drug_disjoint":
        num_drugs = mol_features.shape[0]
        splits = drug_disjoint_split(num_drugs, pairs, labels, train_ratio, val_ratio, seed=seed)
    else:
        splits = random_pair_split(pairs, labels, train_ratio, val_ratio, seed=seed)

    train_pairs, train_labels = splits["train"]
    val_pairs, val_labels = splits["val"]
    test_pairs, test_labels = splits["test"]

    print(f"Dataset split ({split_type}): Train={len(train_pairs)}, Val={len(val_pairs)}, Test={len(test_pairs)}")

    batch_size = config.get("data", {}).get("batch_size", 64)

    # Datasets
    train_dataset = PairwiseDDIDataset(train_pairs, train_labels, mol_features, rel_bias)
    val_dataset = PairwiseDDIDataset(val_pairs, val_labels, mol_features, rel_bias)
    test_dataset = PairwiseDDIDataset(test_pairs, test_labels, mol_features, rel_bias)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Model instantiation
    m_cfg = config.get("model", {})
    model_name = m_cfg.get("name", "gg_mhan")

    if model_name == "baseline_mlp":
        model = BaselineMLP(
            in_dim=m_cfg.get("in_dim", 256),
            hidden_dim=m_cfg.get("hidden_dim", 128),
            dropout=m_cfg.get("dropout", 0.2)
        )
    elif model_name in ["baseline_gat", "baseline_gnn"]:
        model = BaselineGAT(
            in_dim=m_cfg.get("in_dim", 256),
            hidden_dim=m_cfg.get("hidden_dim", 128),
            out_dim=m_cfg.get("out_dim", 128),
            heads=m_cfg.get("heads", 4),
            dropout=m_cfg.get("dropout", 0.2)
        )
    elif model_name == "gg_mhan":
        model = GGMHAN(
            in_dim=m_cfg.get("in_dim", 256),
            embed_dim=m_cfg.get("embed_dim", 128),
            num_heads=m_cfg.get("num_heads", 4),
            num_relations=m_cfg.get("num_relations", 4),
            bias_dim=m_cfg.get("bias_dim", 5),
            num_layers=m_cfg.get("num_layers", 2),
            dropout=m_cfg.get("dropout", 0.1)
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    checkpoint_dir = config.get("training", {}).get("checkpoint_dir", "checkpoints")

    # Trainer
    trainer = DDITrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        checkpoint_dir=checkpoint_dir
    )

    fit_res = trainer.fit(model_name=model_name)

    # Evaluate best checkpoint on test set
    best_ckpt_path = os.path.join(checkpoint_dir, f"{model_name}_best.pt")
    if os.path.exists(best_ckpt_path):
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = trainer.evaluate(test_loader)
        print("\n" + "=" * 50)
        print(f"FINAL TEST SET RESULTS for {model_name}:")
        print(f"  AUROC    : {test_metrics['auroc']:.4f}")
        print(f"  AUPRC    : {test_metrics['auprc']:.4f}")
        print(f"  Accuracy : {test_metrics['accuracy']:.4f}")
        print(f"  F1-Score : {test_metrics['f1']:.4f}")
        print("=" * 50)


if __name__ == "__main__":
    main()

