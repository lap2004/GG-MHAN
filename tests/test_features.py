import unittest
import numpy as np
from src.features.molecular import smiles_to_ecfp, batch_smiles_to_features
from src.features.relational import build_relational_bias_matrix, extract_subgraph_relational_bias


class TestFeatures(unittest.TestCase):
    def test_smiles_to_ecfp(self):
        smiles = "CC(=O)Oc1ccccc1C(=O)O"  # Aspirin
        fp = smiles_to_ecfp(smiles, n_bits=256)
        self.assertEqual(fp.shape, (256,))
        self.assertEqual(fp.dtype, np.float32)
        self.assertGreater(fp.sum(), 0)

    def test_batch_smiles(self):
        smiles_list = ["CC(=O)Oc1ccccc1C(=O)O", "CN(C)C(=N)NC(=N)N"]
        fps = batch_smiles_to_features(smiles_list, n_bits=128)
        self.assertEqual(fps.shape, (2, 128))

    def test_relational_bias_matrix(self):
        num_drugs = 5
        edges = [(0, 1, 0), (1, 2, 1), (3, 4, 2)]
        bias = build_relational_bias_matrix(num_drugs, edges, num_relations=3, max_path_len=2)
        # bias shape: [N, N, num_relations + 1] -> [5, 5, 4]
        self.assertEqual(bias.shape, (5, 5, 4))
        # Direct edge (0, 1) in relation 0
        self.assertEqual(bias[0, 1, 0], 1.0)
        self.assertEqual(bias[1, 0, 0], 1.0)
        # Shortest path channel (index 3) should be non-zero for reachable nodes
        self.assertGreater(bias[0, 1, 3], 0.0)


if __name__ == "__main__":
    unittest.main()

