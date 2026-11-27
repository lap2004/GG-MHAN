import unittest
import torch
from src.models.baselines.mlp import BaselineMLP
from src.models.baselines.gat import BaselineGAT
from src.models.proposed.gg_mhan import GGMHAN


class TestModels(unittest.TestCase):
    def test_baseline_mlp_forward(self):
        B, in_dim = 4, 256
        feat_u = torch.randn(B, in_dim)
        feat_v = torch.randn(B, in_dim)
        model = BaselineMLP(in_dim=in_dim, hidden_dim=64)
        logits = model(feat_u, feat_v)
        self.assertEqual(logits.shape, (B,))

    def test_baseline_gat_forward(self):
        B, in_dim = 4, 256
        feat_u = torch.randn(B, in_dim)
        feat_v = torch.randn(B, in_dim)
        model = BaselineGAT(in_dim=in_dim, hidden_dim=64, out_dim=64, heads=2)
        logits = model(feat_u, feat_v)
        self.assertEqual(logits.shape, (B,))

    def test_gg_mhan_pairwise(self):
        B, in_dim, bias_dim = 4, 256, 5
        feat_u = torch.randn(B, in_dim)
        feat_v = torch.randn(B, in_dim)
        bias_uv = torch.randn(B, bias_dim)
        model = GGMHAN(in_dim=in_dim, embed_dim=64, num_heads=2, num_relations=4, bias_dim=bias_dim)
        logits = model.forward_pairwise(feat_u, feat_v, bias_uv)
        self.assertEqual(logits.shape, (B,))

    def test_gg_mhan_context_set(self):
        B, K, in_dim, bias_dim = 2, 5, 256, 5
        padded_features = torch.randn(B, K, in_dim)
        padded_bias = torch.randn(B, K, K, bias_dim)
        padding_mask = torch.zeros(B, K, dtype=torch.bool)
        padding_mask[:, 4] = True  # last node is padded

        model = GGMHAN(in_dim=in_dim, embed_dim=64, num_heads=2, num_relations=4, bias_dim=bias_dim)
        h, c_S = model.forward_context_set(padded_features, padded_bias, padding_mask)

        self.assertEqual(h.shape, (B, K, 64))
        self.assertEqual(c_S.shape, (B, 64))

        # Test pair prediction conditioned on set context
        logit = model.predict_pair_in_context(h, c_S, u_idx=0, v_idx=1, bias_uv=padded_bias[:, 0, 1])
        self.assertEqual(logit.shape, (B,))


if __name__ == "__main__":
    unittest.main()

