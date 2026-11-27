"""
Graph-Guided Multi-Head Attention (GG-MHA) Module.
Injects relation-aware topological bias B(R) directly into the attention energy logits:
Attention(Q, K, V, R) = Softmax( Q K^T / sqrt(d_k) + gamma * B(R) ) V
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class GraphGuidedMultiHeadAttention(nn.Module):
    """
    Multi-Head Attention augmented with learnable Relational Topological Bias.
    """
    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        bias_dim: int = 5,
        dropout: float = 0.1
    ):
        super(GraphGuidedMultiHeadAttention, self).__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.bias_dim = bias_dim

        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Relational Bias Projection: maps bias channels to per-head bias logits [bias_dim -> num_heads]
        self.bias_projector = nn.Linear(bias_dim, num_heads, bias=False)
        self.gamma = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        relational_bias: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        query: [B, N_q, D]
        key: [B, N_k, D]
        value: [B, N_k, D]
        relational_bias: [B, N_q, N_k, bias_dim] or None
        padding_mask: [B, N_k] boolean mask (True = masked out)
        returns: (output [B, N_q, D], attention_weights [B, num_heads, N_q, N_k])
        """
        B, N_q, _ = query.shape
        _, N_k, _ = key.shape

        # Projections and head reshaping: [B, N, D] -> [B, heads, N, head_dim]
        q = self.q_proj(query).view(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, N_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, N_k, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product logits: [B, heads, N_q, N_k]
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Inject Relational Topological Bias B(R)
        if relational_bias is not None:
            # relational_bias: [B, N_q, N_k, bias_dim] -> [B, N_q, N_k, num_heads]
            projected_bias = self.bias_projector(relational_bias)
            # Transpose to [B, num_heads, N_q, N_k]
            projected_bias = projected_bias.permute(0, 3, 1, 2)
            attn_logits = attn_logits + (self.gamma * projected_bias)

        # Apply padding mask if provided
        if padding_mask is not None:
            # padding_mask: [B, N_k] -> [B, 1, 1, N_k]
            mask_expanded = padding_mask.unsqueeze(1).unsqueeze(2)
            attn_logits = attn_logits.masked_fill(mask_expanded, -1e9)

        # Softmax attention weights
        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights_drop = self.dropout(attn_weights)

        # Weighted value aggregation: [B, heads, N_q, head_dim]
        out = torch.matmul(attn_weights_drop, v)

        # Transpose back and concat heads: [B, N_q, D]
        out = out.transpose(1, 2).contiguous().view(B, N_q, self.embed_dim)
        out = self.out_proj(out)
        out = self.norm(query + self.dropout(out))

        return out, attn_weights


class GraphGuidedTransformerLayer(nn.Module):
    """
    Full Transformer Layer combining Graph-Guided Multi-Head Attention and Position-wise FFN.
    """
    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        bias_dim: int = 5,
        ffn_dim: int = 256,
        dropout: float = 0.1
    ):
        super(GraphGuidedTransformerLayer, self).__init__()
        self.self_attn = GraphGuidedMultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            bias_dim=bias_dim,
            dropout=dropout
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        relational_bias: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, N, embed_dim]
        returns: (out [B, N, embed_dim], attn_weights [B, heads, N, N])
        """
        attn_out, attn_weights = self.self_attn(
            query=x,
            key=x,
            value=x,
            relational_bias=relational_bias,
            padding_mask=padding_mask
        )
        out = self.norm(attn_out + self.ffn(attn_out))
        return out, attn_weights

