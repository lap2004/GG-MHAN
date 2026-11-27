"""
Unit and Integration Test Suite for V3 Models.
Tests:
1. BaselineMLPv3: shape and permutation symmetry pred(u, v) == pred(v, u).
2. BaselineGATv3: G_train encoding and symmetrized link prediction.
3. GGMHANv3: full graph encoding, graph-guided attention, strict symmetry, and standalone mobile forward pass.
"""

import os
import sys
import unittest
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.v3.baselines.mlp import BaselineMLPv3
from src.models.v3.baselines.gat import BaselineGATv3
from src.models.v3.proposed.gg_mhan_v3 import GGMHANv3


class TestV3Models(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.num_drugs = 20
        self.in_dim = 1024
        self.batch_size = 8
        self.x = torch.randn(self.num_drugs, self.in_dim)
        
        # Build symmetric adjacency with self loops
        adj = (torch.rand(self.num_drugs, self.num_drugs) > 0.6).float()
        adj = torch.maximum(adj, adj.T)
        torch.diagonal(adj).fill_(1.0)
        self.adj = adj

        self.bias = torch.randn(self.batch_size, 4)
        self.idx_u = torch.randint(0, self.num_drugs, (self.batch_size,))
        self.idx_v = torch.randint(0, self.num_drugs, (self.batch_size,))

    def test_01_mlp_symmetry_and_shapes(self):
        model = BaselineMLPv3(in_dim=self.in_dim, hidden_dim=256)
        model.eval()

        fu = self.x[self.idx_u]
        fv = self.x[self.idx_v]

        with torch.no_grad():
            out_uv = model(fu, fv)
            out_vu = model(fv, fu)

        self.assertEqual(out_uv.shape, torch.Size([self.batch_size]))
        diff = torch.abs(out_uv - out_vu).max().item()
        self.assertLess(diff, 1e-6, f"MLP is not symmetric: max diff {diff}")

    def test_02_gat_symmetry_and_shapes(self):
        model = BaselineGATv3(in_dim=self.in_dim, hidden_dim=256, out_dim=128, heads=4)
        model.eval()

        with torch.no_grad():
            h = model.encode(self.x, self.adj)
            self.assertEqual(h.shape, torch.Size([self.num_drugs, 128]))

            hu = h[self.idx_u]
            hv = h[self.idx_v]
            out_uv = model.forward_pairwise(hu, hv)
            out_vu = model.forward_pairwise(hv, hu)

        self.assertEqual(out_uv.shape, torch.Size([self.batch_size]))
        diff = torch.abs(out_uv - out_vu).max().item()
        self.assertLess(diff, 1e-6, f"GAT is not symmetric: max diff {diff}")

    def test_03_ggmhan_symmetry_and_shapes(self):
        model = GGMHANv3(in_dim=self.in_dim, hidden_dim=256, embed_dim=128, num_heads=4, bias_dim=4)
        model.eval()

        with torch.no_grad():
            h = model.encode_graph(self.x, self.adj)
            self.assertEqual(h.shape, torch.Size([self.num_drugs, 128]))

            hu = h[self.idx_u]
            hv = h[self.idx_v]
            out_uv = model.forward_pairwise_from_embeds(hu, hv, self.bias)
            out_vu = model.forward_pairwise_from_embeds(hv, hu, self.bias)

        self.assertEqual(out_uv.shape, torch.Size([self.batch_size]))
        diff = torch.abs(out_uv - out_vu).max().item()
        self.assertLess(diff, 1e-6, f"GGMHANv3 is not symmetric: max diff {diff}")

    def test_04_ggmhan_standalone(self):
        model = GGMHANv3(in_dim=self.in_dim, hidden_dim=256, embed_dim=128, num_heads=4, bias_dim=4)
        model.eval()

        fu = self.x[self.idx_u]
        fv = self.x[self.idx_v]

        with torch.no_grad():
            out_standalone = model.forward_standalone(fu, fv, self.bias)

        self.assertEqual(out_standalone.shape, torch.Size([self.batch_size]))
        self.assertFalse(torch.isnan(out_standalone).any())


if __name__ == "__main__":
    unittest.main()

