"""
Hardened Baseline GAT v2 for Link Prediction.
Properly encodes all drug nodes through Graph Attention layers using G_train adjacency,
then predicts pairwise interaction using symmetrized node representations.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
        super(GATLayer, self).__init__()
        self.heads = heads
        self.head_dim = out_dim // heads
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.attn_src = nn.Parameter(torch.empty(1, heads, 1, self.head_dim))
        self.attn_dst = nn.Parameter(torch.empty(1, heads, 1, self.head_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x: [N, in_dim]
        adj: [N, N] binary/weighted adjacency
        """
        N = x.shape[0]
        h = self.linear(x).view(N, self.heads, self.head_dim)
        h_t = h.transpose(0, 1).unsqueeze(0)

        score_src = (h_t * self.attn_src).sum(dim=-1, keepdim=True)
        score_dst = (h_t * self.attn_dst).sum(dim=-1, keepdim=True)

        scores = score_src + score_dst.transpose(-2, -1)
        scores = self.leaky_relu(scores)

        mask = (adj == 0).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, h_t)
        out = out.squeeze(0).transpose(0, 1).contiguous().view(N, -1)
        return out


class BaselineGATv2(nn.Module):
    """
    Symmetric GAT link prediction baseline.
    """
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        out_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.2
    ):
        super(BaselineGATv2, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.gat1 = GATLayer(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATLayer(hidden_dim, out_dim, heads=1, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

        # Symmetrized predictor: sum, abs_diff, hadamard -> 3 * out_dim
        self.predictor = nn.Sequential(
            nn.Linear(out_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(F.gelu(self.gat1(x, adj)))
        h1 = self.dropout(h1)
        h2 = self.norm2(F.gelu(self.gat2(h1, adj)))
        return h2

    def forward_pairwise(
        self,
        hu: torch.Tensor,
        hv: torch.Tensor
    ) -> torch.Tensor:
        sum_repr = hu + hv
        diff_repr = torch.abs(hu - hv)
        prod_repr = hu * hv
        x = torch.cat([sum_repr, diff_repr, prod_repr], dim=-1)
        return self.predictor(x).squeeze(-1)

