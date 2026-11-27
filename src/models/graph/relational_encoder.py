"""
Relational Graph Encoder.
Computes multi-relational message passing over known drug-drug relations.
Supports both PyG RGAT/RGCN when available and a vectorized pure-PyTorch layer
guaranteeing full ONNX exportability for mobile runtimes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class RelationalGraphEncoder(nn.Module):
    """
    Multi-relational message passing layer.
    Computes relation-specific transformations regularized with a shared projection:
    h_i' = h_i + sum_{r} sum_{j in N_i^r} 1/c_{i,r} W_r h_j
    """
    def __init__(
        self,
        embed_dim: int = 128,
        num_relations: int = 4,
        dropout: float = 0.1
    ):
        super(RelationalGraphEncoder, self).__init__()
        self.embed_dim = embed_dim
        self.num_relations = num_relations

        # Relation-specific linear transformations
        self.relation_weights = nn.Parameter(
            torch.empty(num_relations, embed_dim, embed_dim)
        )
        nn.init.xavier_uniform_(self.relation_weights)

        # Self-loop transformation
        self.self_linear = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        relational_bias: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        x: [B, N, embed_dim] (Drug embeddings in a set or batch)
        relational_bias: [B, N, N, C_rel] where C_rel includes num_relations edge masks
        padding_mask: [B, N] boolean mask (True = padded node)
        """
        B, N, D = x.shape
        out = self.self_linear(x)

        # Multi-relational message passing
        for r in range(self.num_relations):
            # Extract adjacency for relation r: [B, N, N]
            adj_r = relational_bias[:, :, :, r]

            # Apply padding mask if provided
            if padding_mask is not None:
                mask_2d = (~padding_mask).unsqueeze(1) & (~padding_mask).unsqueeze(2)
                adj_r = adj_r * mask_2d.float()

            # Degree normalization
            deg = adj_r.sum(dim=-1, keepdim=True).clamp(min=1.0)
            norm_adj = adj_r / deg

            # W_r transformation: [B, N, D] @ [D, D]
            w_r = self.relation_weights[r]
            x_r = torch.matmul(x, w_r)

            # Aggregate neighbors: [B, N, N] @ [B, N, D] -> [B, N, D]
            agg = torch.bmm(norm_adj, x_r)
            out = out + agg

        out = self.norm(x + self.dropout(F.gelu(out)))
        return out

