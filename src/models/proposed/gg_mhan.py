"""
Graph-Guided Multi-Head Attention Network (GG-MHAN).
Proposed deep learning architecture integrating:
1. Molecular structural encoding.
2. Multi-relational graph convolution.
3. Graph-Guided Multi-Head Attention with topological bias B(R).
4. Permutation-invariant medication set context modeling.
5. High-performance ONNX exportability for Android on-device inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, Any

from ..encoders.drug_encoder import DrugMolecularEncoder
from ..graph.relational_encoder import RelationalGraphEncoder
from ..attention.gg_mha import GraphGuidedTransformerLayer


class GGMHAN(nn.Module):
    """
    Graph-Guided Multi-Head Attention Network for Pairwise & Context-Aware DDI Prediction.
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
        super(GGMHAN, self).__init__()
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

        # 5. Direct Pairwise Relational Bias Fusion
        self.bias_mlp = nn.Sequential(
            nn.Linear(bias_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16)
        )

        # 6. Interaction Prediction Head
        # Inputs: hu [D], hv [D], hadamard [D], bias_rep [16], context [D] -> 4*D + 16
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
        Fast pairwise forward pass (Task A).
        feat_u: [B, in_dim]
        feat_v: [B, in_dim]
        bias_uv: [B, bias_dim]
        returns logits: [B]
        """
        hu = self.mol_encoder(feat_u)
        hv = self.mol_encoder(feat_v)

        # Pairwise 2-node graph-guided attention
        # Shape: [B, 2, embed_dim]
        pair_stack = torch.stack([hu, hv], dim=1)

        # Construct pairwise bias tensor: [B, 2, 2, bias_dim]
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
        hadamard = hu_ref * hv_ref
        bias_rep = self.bias_mlp(bias_uv)

        # Null context for independent pairwise
        dummy_context = torch.zeros_like(hu_ref)

        head_input = torch.cat([hu_ref, hv_ref, hadamard, bias_rep, dummy_context], dim=-1)
        logits = self.pred_head(head_input).squeeze(-1)
        return logits

    def forward_context_set(
        self,
        padded_features: torch.Tensor,
        padded_bias: torch.Tensor,
        padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Context-aware medication set forward pass (Task B).
        padded_features: [B, K, in_dim]
        padded_bias: [B, K, K, bias_dim]
        padding_mask: [B, K] boolean mask (True = pad)
        returns: (refined_features [B, K, embed_dim], context_vector [B, embed_dim])
        """
        # 1. Project molecular features
        h = self.mol_encoder(padded_features)

        # 2. Relational graph convolution
        h = self.rel_encoder(h, padded_bias, padding_mask)

        # 3. Stacked Graph-Guided Transformer
        for layer in self.layers:
            h, _ = layer(h, relational_bias=padded_bias, padding_mask=padding_mask)

        # 4. Attentive permutation-invariant set pooling
        # pool_logits: [B, K, 1]
        pool_logits = self.context_attn_pool(h)
        pool_logits = pool_logits.masked_fill(padding_mask.unsqueeze(-1), -1e9)
        alpha = F.softmax(pool_logits, dim=1)
        # c_S: [B, embed_dim]
        c_S = torch.sum(alpha * h, dim=1)

        return h, c_S

    def predict_pair_in_context(
        self,
        h_set: torch.Tensor,
        c_S: torch.Tensor,
        u_idx: int,
        v_idx: int,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        """
        Predicts pairwise interaction logit conditioned on medication set context c_S.
        """
        hu = h_set[:, u_idx]
        hv = h_set[:, v_idx]
        hadamard = hu * hv
        bias_rep = self.bias_mlp(bias_uv)

        head_input = torch.cat([hu, hv, hadamard, bias_rep, c_S], dim=-1)
        logit = self.pred_head(head_input).squeeze(-1)
        return logit

    def export_forward(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        bias_uv: torch.Tensor
    ) -> torch.Tensor:
        """
        Dedicated export endpoint for ONNX Runtime Mobile.
        Guarantees strict static/dynamic tensor compatibility and single-output probabilities.
        """
        logits = self.forward_pairwise(feat_u, feat_v, bias_uv)
        probs = torch.sigmoid(logits)
        return probs

    def forward(
        self,
        feat_u: torch.Tensor,
        feat_v: torch.Tensor,
        bias_uv: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Default forward call executes pairwise prediction.
        """
        if bias_uv is None:
            bias_uv = torch.zeros(feat_u.shape[0], self.bias_dim, device=feat_u.device)
        return self.forward_pairwise(feat_u, feat_v, bias_uv)

