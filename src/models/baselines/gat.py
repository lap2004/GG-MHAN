"""
Graph Attention Network (GAT) baseline for DDI prediction.
Computes multi-head attention over graph neighborhoods.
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
        # [N, heads, head_dim]
        h = self.linear(x).view(N, self.heads, self.head_dim)
        # [1, heads, N, head_dim]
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


class BaselineGAT(nn.Module):
    """
    Graph Attention Network baseline for DDI prediction.
    """
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        out_dim: int = 128,
        heads: int = 4,
        dropout: float = 0.2
    ):
        super(BaselineGAT, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.gat1 = GATLayer(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.gat2 = GATLayer(hidden_dim, out_dim, heads=1, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

        # Standalone projection for pairwise testing when node_embeds is omitted
        self.standalone_proj = nn.Linear(in_dim, out_dim)

        self.predictor = nn.Sequential(
            nn.Linear(out_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(F.gelu(self.gat1(x, adj)))
        h1 = self.dropout(h1)
        h2 = self.norm2(F.gelu(self.gat2(h1, adj)))
        return h2

    def forward(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        node_embeds: torch.Tensor = None,
        u_idx: torch.Tensor = None,
        v_idx: torch.Tensor = None
    ) -> torch.Tensor:
        if node_embeds is not None and u_idx is not None and v_idx is not None:
            hu = node_embeds[u_idx]
            hv = node_embeds[v_idx]
        else:
            hu = self.norm2(F.gelu(self.standalone_proj(feat_u)))
            hv = self.norm2(F.gelu(self.standalone_proj(feat_v)))

        hadamard = hu * hv
        pair_feat = torch.cat([hu, hv, hadamard], dim=-1)
        logits = self.predictor(pair_feat)
        return logits.squeeze(-1)
