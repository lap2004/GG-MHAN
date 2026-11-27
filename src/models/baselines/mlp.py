"""
Multi-Layer Perceptron (MLP) baseline for pairwise DDI prediction.
Concatenates molecular feature vectors of two drugs and predicts interaction probability.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineMLP(nn.Module):
    """
    Feed-Forward Deep Neural Network operating on concatenated molecular fingerprints:
    Input: [feat_u, feat_v, feat_u * feat_v]
    """
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        dropout: float = 0.2
    ):
        super(BaselineMLP, self).__init__()
        # Input features: u, v, Hadamard product u*v -> 3 * in_dim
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
        """
        feat_u: [B, in_dim]
        feat_v: [B, in_dim]
        returns logits: [B, 1]
        """
        hadamard = feat_u * feat_v
        x = torch.cat([feat_u, feat_v, hadamard], dim=-1)
        logits = self.net(x)
        return logits.squeeze(-1)

