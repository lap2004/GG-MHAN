"""
Baseline Molecular MLP (V3 Real).
Permutation-invariant feed-forward network operating on 1024-bit Morgan fingerprints: [u + v, |u - v|, u * v].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineMLPv3(nn.Module):
    def __init__(
        self,
        in_dim: int = 1024,
        hidden_dim: int = 256,
        dropout: float = 0.2
    ):
        super(BaselineMLPv3, self).__init__()
        # Symmetrized input: (u + v), |u - v|, (u * v) -> 3 * in_dim
        concat_dim = 3 * in_dim
        self.net = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, feat_u: torch.Tensor, feat_v: torch.Tensor) -> torch.Tensor:
        sum_repr = feat_u + feat_v
        diff_repr = torch.abs(feat_u - feat_v)
        prod_repr = feat_u * feat_v
        x = torch.cat([sum_repr, diff_repr, prod_repr], dim=-1)
        return self.net(x).squeeze(-1)

