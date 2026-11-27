"""
Training orchestrator for DDI prediction models.
Manages training loop, validation, early stopping, optimizer, scheduler, and checkpoint persistence.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, Any, Optional
from ..evaluation.metrics import compute_binary_metrics


class DDITrainer:
    """
    Standardized trainer for baseline and proposed DDI architectures.
    """
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        config: Dict[str, Any],
        device: torch.device,
        checkpoint_dir: str = "checkpoints"
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Loss function with positive class weighting if requested
        pos_weight = config.get("pos_weight", 1.0)
        if pos_weight != 1.0:
            pw_tensor = torch.tensor([pos_weight], device=device)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        # Optimizer
        lr = float(config.get("lr", 1e-3))
        weight_decay = float(config.get("weight_decay", 1e-4))
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        # Learning Rate Scheduler
        epochs = config.get("epochs", 30)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)

        self.epochs = epochs
        self.early_stopping_patience = config.get("patience", 8)
        self.best_val_auroc = 0.0
        self.best_epoch = 0
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_auroc": [],
            "val_auprc": [],
            "val_f1": []
        }

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in self.train_loader:
            feat_u = batch["feat_u"].to(self.device)
            feat_v = batch["feat_v"].to(self.device)
            bias_uv = batch.get("bias_uv", None)
            if bias_uv is not None:
                bias_uv = bias_uv.to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()

            if hasattr(self.model, "forward_pairwise") and bias_uv is not None:
                logits = self.model.forward_pairwise(feat_u, feat_v, bias_uv)
            elif bias_uv is not None and "bias_uv" in self.model.forward.__code__.co_varnames:
                logits = self.model(feat_u, feat_v, bias_uv)
            else:
                logits = self.model(feat_u, feat_v)

            loss = self.criterion(logits, labels)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        self.scheduler.step()
        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_labels = []
        all_scores = []
        num_batches = 0

        for batch in loader:
            feat_u = batch["feat_u"].to(self.device)
            feat_v = batch["feat_v"].to(self.device)
            bias_uv = batch.get("bias_uv", None)
            if bias_uv is not None:
                bias_uv = bias_uv.to(self.device)
            labels = batch["label"].to(self.device)

            if hasattr(self.model, "forward_pairwise") and bias_uv is not None:
                logits = self.model.forward_pairwise(feat_u, feat_v, bias_uv)
            elif bias_uv is not None and "bias_uv" in self.model.forward.__code__.co_varnames:
                logits = self.model(feat_u, feat_v, bias_uv)
            else:
                logits = self.model(feat_u, feat_v)

            loss = self.criterion(logits, labels)
            scores = torch.sigmoid(logits)

            total_loss += loss.item()
            num_batches += 1

            all_labels.extend(labels.cpu().numpy().tolist())
            all_scores.extend(scores.cpu().numpy().tolist())

        avg_loss = total_loss / max(num_batches, 1)
        metrics = compute_binary_metrics(np.array(all_labels), np.array(all_scores))
        metrics["loss"] = avg_loss
        return metrics

    def fit(self, model_name: str = "model") -> Dict[str, Any]:
        print(f"Starting training for {model_name} on {self.device} ({self.epochs} epochs)...")
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)
            elapsed = time.time() - t0

            val_auroc = val_metrics["auroc"]
            val_auprc = val_metrics["auprc"]
            val_f1 = val_metrics["f1"]
            val_loss = val_metrics["loss"]

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_auroc"].append(val_auroc)
            self.history["val_auprc"].append(val_auprc)
            self.history["val_f1"].append(val_f1)

            print(
                f"Epoch [{epoch:02d}/{self.epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val AUROC: {val_auroc:.4f} | "
                f"Val AUPRC: {val_auprc:.4f} | "
                f"Val F1: {val_f1:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Checkpoint on best validation AUROC
            if val_auroc > self.best_val_auroc:
                self.best_val_auroc = val_auroc
                self.best_epoch = epoch
                patience_counter = 0
                save_path = os.path.join(self.checkpoint_dir, f"{model_name}_best.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": self.config
                }, save_path)
                print(f"  --> Saved new best checkpoint to {save_path} (AUROC: {val_auroc:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    print(f"Early stopping triggered at epoch {epoch} (No improvement for {self.early_stopping_patience} epochs).")
                    break

        print(f"Training completed. Best epoch: {self.best_epoch} with Val AUROC: {self.best_val_auroc:.4f}")
        return {
            "best_epoch": self.best_epoch,
            "best_val_auroc": self.best_val_auroc,
            "history": self.history
        }

