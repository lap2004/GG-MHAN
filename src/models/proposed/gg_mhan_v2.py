"""
Graph-Guided Multi-Head Attention Network v2 (GG-MHAN v2).
Scientifically hardened architecture with:
1. Leakage-free relational topological attention bias.
2. Mathematically guaranteed pair-permutation symmetry: pred(u, v) == pred(v, u).
3. Permutation-invariant medication set context pooling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, Any

from ..encoders.drug_encoder import DrugMolecularEncoder
from ..graph.relational_encoder import RelationalGraphEncoder
from ..attention.gg_mha import GraphGuidedTransformerLayer


class GGMHANv2(nn.Module):
    """
    Hardened GG-MHAN Architecture with Symmetrized Prediction Head.
    """
    def __init__(
        self,
        in_dim: int = 256,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_relations: int = 4,
        bias_dim: int = 5,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super(GGMHANv2, self).__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_relations = num_relations
        self.bias_dim = bias_dim

        # 1. Drug molecular encoder
        self.mol_encoder = DrugMolecularEncoder(
            in_dim=in_dim,
            hidden_dim=embed_dim,
            out_dim=embed_dim,
            dropout=dropout
        )

        # 2. Relational graph encoder
        self.rel_encoder = RelationalGraphEncoder(
            embed_dim=embed_dim,
            num_relations=num_relations,
            dropout=dropout
        )

        # 3. Stack of Graph-Guided Transformer Layers
        self.layers = nn.ModuleList([
            GraphGuidedTransformerLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                bias_dim=bias_dim,
                ffn_dim=embed_dim * 2,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # 4. Attentive Context Pooling for Medication Sets
        self.context_attn_pool = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # 5. Relational Bias Projection
        self.bias_mlp = nn.Sequential(
            nn.Linear(bias_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16)
        )

        # 6. Symmetrized Prediction Head
        # Symmetrized features: sum (D), abs_diff (D), hadamard (D), bias_rep (16), context (D) -> 4*D + 16
        in_head_dim = 4 * embed_dim + 16
        self.pred_head = nn.Sequential(
            nn.Linear(in_head_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward_pairwise(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        """
        Symmetric pairwise forward pass.
        Guarantees pred(u, v) == pred(v, u).
        """
        hu = self.mol_encoder(feat_u)
        hv = self.mol_encoder(feat_v)

        # Pairwise 2-node graph-guided attention
        pair_stack = torch.stack([hu, hv], dim=1)

        B = feat_u.shape[0]
        pair_bias = torch.zeros(B, 2, 2, self.bias_dim, device=feat_u.device, dtype=feat_u.dtype)
        pair_bias[:, 0, 1] = bias_uv
        pair_bias[:, 1, 0] = bias_uv

        # Pass through GG-MHA layers
        h_refined = pair_stack
        for layer in self.layers:
            h_refined, _ = layer(h_refined, relational_bias=pair_bias)

        hu_ref = h_refined[:, 0]
        hv_ref = h_refined[:, 1]

        # Symmetrized representations: Invariant under (u, v) <-> (v, u) exchange
        sum_repr = hu_ref + hv_ref
        diff_repr = torch.abs(hu_ref - hv_ref)
        prod_repr = hu_ref * hv_ref
        bias_rep = self.bias_mlp(bias_uv)

        dummy_context = torch.zeros_like(hu_ref)
        head_input = torch.cat([sum_repr, diff_repr, prod_repr, bias_rep, dummy_context], dim=-1)
        logits = self.pred_head(head_input).squeeze(-1)
        return logits

    def forward_context_set(
        self,
        padded_features: torch.Tensor,
        padded_bias: torch.Tensor,
        padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Context-aware medication set forward pass.
        """
        h = self.mol_encoder(padded_features)
        h = self.rel_encoder(h, padded_bias, padding_mask)

        for layer in self.layers:
            h, _ = layer(h, relational_bias=padded_bias, padding_mask=padding_mask)

        # Attentive set pooling
        attn_logits = self.context_attn_pool(h).squeeze(-1)
        if padding_mask is not None:
            attn_logits = attn_logits.masked_fill(padding_mask, -1e9)
        attn_weights = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        c_S = torch.sum(attn_weights * h, dim=1)

        return h, c_S

    def predict_pair_in_context(
        self,
        h_set: torch.Tensor,
        c_S: torch.Tensor,
        u_local: int,
        v_local: int,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        """
        Symmetric pair prediction conditioned on set context c_S.
        """
        hu_ref = h_set[:, u_local]
        hv_ref = h_set[:, v_local]

        sum_repr = hu_ref + hv_ref
        diff_repr = torch.abs(hu_ref - hv_ref)
        prod_repr = hu_ref * hv_ref
        bias_rep = self.bias_mlp(bias_uv)

        head_input = torch.cat([sum_repr, diff_repr, prod_repr, bias_rep, c_S], dim=-1)
        logits = self.pred_head(head_input).squeeze(-1)
        return logits

