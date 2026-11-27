"""
Graph Convolutional Network (GCN) baseline for DDI prediction.
Learns drug node representations through normalized adjacency message passing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineGCN(nn.Module):
    """
    2-layer Graph Convolutional Network operating on global drug interaction network.
    """
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        out_dim: int = 128,
        dropout: float = 0.2
    ):
        super(BaselineGCN, self).__init__()
        self.conv1 = nn.Linear(in_dim, hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, out_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

        # Bilinear / MLP link predictor head
        self.predictor = nn.Sequential(
            nn.Linear(out_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: [N, in_dim]
        adj: [N, N] normalized adjacency matrix
        """
        # Layer 1
        h1 = self.conv1(torch.matmul(adj, x))
        h1 = self.norm1(F.gelu(h1))
        h1 = self.dropout(h1)

        # Layer 2
        h2 = self.conv2(torch.matmul(adj, h1))
        h2 = self.norm2(F.gelu(h2))
        return h2

    def forward(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        node_embeds: torch.Tensor = None,
        u_idx: torch.Tensor = None,
        v_idx: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Predicts interaction logit for pairs.
        """
        if node_embeds is not None and u_idx is not None and v_idx is not None:
            hu = node_embeds[u_idx]
            hv = node_embeds[v_idx]
        else:
            # Fallback to direct projection if global graph not passed
            hu = self.norm2(self.conv2(F.gelu(self.conv1(feat_u))))
            hv = self.norm2(self.conv2(F.gelu(self.conv1(feat_v))))

        hadamard = hu * hv
        pair_feat = torch.cat([hu, hv, hadamard], dim=-1)
        logits = self.predictor(pair_feat)
        return logits.squeeze(-1)

