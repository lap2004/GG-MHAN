"""
GG-MHAN v3: Multi-Hop Relational Graph-Guided Attention Network.
Proposed unified architecture:
1. RDKit Morgan Molecular Encoder (1024-bit -> 128 latent space).
2. Multi-Hop Graph Neighborhood Convolution over G_train.
3. Graph-Guided Multi-Head Cross-Attention with Geodesic Shortest-Path Bias B(R).
4. Mathematically Symmetrized Link Prediction Head (pred(u, v) == pred(v, u)).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any


class GraphGuidedAttentionLayer(nn.Module):
    """
    Multi-Head Attention augmented with learnable Relational Topological Bias:
    Attn(Q, K, V, B) = Softmax( Q K^T / sqrt(d_k) + gamma * Proj_B(B) ) V
    """
    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        bias_dim: int = 4,
        dropout: float = 0.1
    ):
        super(GraphGuidedAttentionLayer, self).__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.bias_projector = nn.Linear(bias_dim, num_heads, bias=False)
        self.gamma = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relational_bias: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N_q, _ = query.shape
        _, N_k, _ = key.shape

        q = self.q_proj(query).view(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, N_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, N_k, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale

        if relational_bias is not None:
            # relational_bias: [B, N_q, N_k, bias_dim] -> [B, N_q, N_k, num_heads]
            proj_bias = self.bias_projector(relational_bias).permute(0, 3, 1, 2)
            attn_logits = attn_logits + (self.gamma * proj_bias)

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights_drop = self.dropout(attn_weights)

        out = torch.matmul(attn_weights_drop, v)
        out = out.transpose(1, 2).contiguous().view(B, N_q, self.embed_dim)
        out = self.out_proj(out)
        out = self.norm(query + self.dropout(out))
        return out, attn_weights


class GGMHANv3(nn.Module):
    """
    Proposed GG-MHAN v3 Architecture.
    """
    def __init__(
        self,
        in_dim: int = 1024,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        num_heads: int = 4,
        bias_dim: int = 4,
        num_gnn_layers: int = 2,
        dropout: float = 0.1
    ):
        super(GGMHANv3, self).__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.bias_dim = bias_dim

        # 1. Molecular Structural Encoder
        self.mol_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        # 2. Multi-Hop Graph Convolution Layers (GNN Backbone over G_train)
        self.gnn_weights = nn.ParameterList([
            nn.Parameter(torch.empty(embed_dim, embed_dim))
            for _ in range(num_gnn_layers)
        ])
        for w in self.gnn_weights:
            nn.init.xavier_uniform_(w)

        self.gnn_norms = nn.ModuleList([
            nn.LayerNorm(embed_dim)
            for _ in range(num_gnn_layers)
        ])
        self.dropout = nn.Dropout(dropout)

        # 3. Graph-Guided Multi-Head Cross-Attention Layer
        self.gg_attention = GraphGuidedAttentionLayer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            bias_dim=bias_dim,
            dropout=dropout
        )

        # 4. Topological Bias MLP
        self.bias_mlp = nn.Sequential(
            nn.Linear(bias_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16)
        )

        # 5. Symmetrized Link Prediction Head
        # Inputs: sum (embed_dim), abs_diff (embed_dim), hadamard (embed_dim), bias_rep (16) -> 3*embed_dim + 16
        in_head_dim = 3 * embed_dim + 16
        self.pred_head = nn.Sequential(
            nn.Linear(in_head_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def encode_graph(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Encodes all drugs through molecular projection + multi-hop neighborhood convolution.
        x: [N, in_dim]
        adj: [N, N] binary/normalized adjacency matrix of G_train
        """
        h = self.mol_encoder(x)
        
        # Degree normalization of adjacency
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        norm_adj = adj / deg

        for w, norm in zip(self.gnn_weights, self.gnn_norms):
            # Graph message passing: norm_adj @ h @ w
            h_trans = torch.matmul(h, w)
            agg = torch.matmul(norm_adj, h_trans)
            h = norm(h + self.dropout(F.gelu(agg)))

        return h

    def forward_pairwise_from_embeds(
        self,
        zu: torch.Tensor,
        zv: torch.Tensor,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass for query pair (u, v) using enriched node representations zu, zv.
        Guarantees pred(u, v) == pred(v, u).
        zu: [B, embed_dim]
        zv: [B, embed_dim]
        bias_uv: [B, bias_dim]
        """
        B = zu.shape[0]

        # Stack into 2-node sequence [B, 2, embed_dim]
        pair_seq = torch.stack([zu, zv], dim=1)

        # Build pair bias tensor [B, 2, 2, bias_dim]
        pair_bias = torch.zeros(B, 2, 2, self.bias_dim, device=zu.device, dtype=zu.dtype)
        pair_bias[:, 0, 1] = bias_uv
        pair_bias[:, 1, 0] = bias_uv

        # Cross-attention with topological bias
        refined_seq, _ = self.gg_attention(pair_seq, pair_seq, pair_seq, relational_bias=pair_bias)

        zu_ref = refined_seq[:, 0]
        zv_ref = refined_seq[:, 1]

        # Symmetrized features
        sum_repr = zu_ref + zv_ref
        diff_repr = torch.abs(zu_ref - zv_ref)
        prod_repr = zu_ref * zv_ref
        bias_rep = self.bias_mlp(bias_uv)

        head_input = torch.cat([sum_repr, diff_repr, prod_repr, bias_rep], dim=-1)
        logits = self.pred_head(head_input).squeeze(-1)
        return logits

    def forward_standalone(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        """
        Fast standalone forward pass without full graph encoding (for mobile edge inference).
        Uses molecular encoder directly followed by graph-guided attention.
        """
        zu = self.mol_encoder(feat_u)
        zv = self.mol_encoder(feat_v)
        return self.forward_pairwise_from_embeds(zu, zv, bias_uv)

