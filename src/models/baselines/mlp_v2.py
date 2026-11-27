"""
Symmetrized Baseline MLP v2 for Pairwise DDI Prediction.
Computes permutation-invariant molecular representation: [u + v, |u - v|, u * v].
Guarantees pred(u, v) == pred(v, u).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineMLPv2(nn.Module):
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.2
    ):
        super(BaselineMLPv2, self).__init__()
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
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, feat_u: torch.Tensor, feat_v: torch.Tensor) -> torch.Tensor:
        sum_repr = feat_u + feat_v
        diff_repr = torch.abs(feat_u - feat_v)
        prod_repr = feat_u * feat_v
        x = torch.cat([sum_repr, diff_repr, prod_repr], dim=-1)
        logits = self.net(x)
        return logits.squeeze(-1)

