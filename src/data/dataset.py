"""
PyTorch Dataset and DataLoader wrappers for Pairwise DDI (Task A) and Context-Aware Medication Sets (Task B).
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Dict, Any, Optional


class PairwiseDDIDataset(Dataset):
    """
    Dataset for Task A: Pairwise Drug-Drug Interaction.
    Returns:
    - feat_u: molecular feature vector of Drug U [D_mol]
    - feat_v: molecular feature vector of Drug V [D_mol]
    - bias_uv: relational bias vector between U and V [C_rel]
    - label: binary interaction label (0 or 1)
    """
    def __init__(
        self,
        pairs: List[Tuple[int, int]],
        labels: List[int],
        molecular_features: np.ndarray,
        relational_bias: Optional[np.ndarray] = None
    ):
        self.pairs = pairs
        self.labels = labels
        self.molecular_features = torch.tensor(molecular_features, dtype=torch.float32)
        self.relational_bias = torch.tensor(relational_bias, dtype=torch.float32) if relational_bias is not None else None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        u, v = self.pairs[idx]
        feat_u = self.molecular_features[u]
        feat_v = self.molecular_features[v]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        item = {
            "u": torch.tensor(u, dtype=torch.long),
            "v": torch.tensor(v, dtype=torch.long),
            "feat_u": feat_u,
            "feat_v": feat_v,
            "label": label
        }

        if self.relational_bias is not None:
            # bias between u and v across all channels
            bias_uv = self.relational_bias[u, v]
            item["bias_uv"] = bias_uv

        return item


class ContextAwareDDIDataset(Dataset):
    """
    Dataset for Task B: Context-Aware Multi-Drug Regimen Interaction.
    Given a set S = {d_1, d_2, ..., d_k}, returns:
    - set_features: [k, D_mol]
    - set_bias: [k, k, C_rel]
    - pairs within set: (i, j, label)
    """
    def __init__(
        self,
        medication_sets: List[Dict[str, Any]],
        molecular_features: np.ndarray,
        relational_bias: np.ndarray
    ):
        self.medication_sets = medication_sets
        self.molecular_features = torch.tensor(molecular_features, dtype=torch.float32)
        self.relational_bias = torch.tensor(relational_bias, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.medication_sets)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.medication_sets[idx]
        drug_indices = item["drug_indices"]
        k = len(drug_indices)

        # Gather drug features for this set
        set_features = self.molecular_features[drug_indices]  # [k, D_mol]

        # Gather relational bias submatrix
        idx_tensor = torch.tensor(drug_indices, dtype=torch.long)
        set_bias = self.relational_bias[idx_tensor][:, idx_tensor]  # [k, k, C_rel]

        return {
            "set_id": item["set_id"],
            "drug_indices": idx_tensor,
            "set_features": set_features,
            "set_bias": set_bias,
            "pairs": item["pairs"]
        }


def collate_context_sets(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Pads variable-length medication sets to max length in the batch.
    Creates padding mask of shape [B, max_k] where True indicates padded token.
    """
    batch_size = len(batch)
    max_k = max(len(b["drug_indices"]) for b in batch)
    feat_dim = batch[0]["set_features"].shape[-1]
    bias_dim = batch[0]["set_bias"].shape[-1]

    padded_features = torch.zeros(batch_size, max_k, feat_dim, dtype=torch.float32)
    padded_bias = torch.zeros(batch_size, max_k, max_k, bias_dim, dtype=torch.float32)
    padding_mask = torch.ones(batch_size, max_k, dtype=torch.bool)  # True = mask/pad

    for b_idx, item in enumerate(batch):
        k = len(item["drug_indices"])
        padded_features[b_idx, :k] = item["set_features"]
        padded_bias[b_idx, :k, :k] = item["set_bias"]
        padding_mask[b_idx, :k] = False  # False = valid token

    return {
        "padded_features": padded_features,
        "padded_bias": padded_bias,
        "padding_mask": padding_mask,
        "batch_raw": batch
    }

