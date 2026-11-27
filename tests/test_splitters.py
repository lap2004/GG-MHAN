import unittest
from src.data.splitters import random_pair_split, drug_disjoint_split, verify_zero_leakage


class TestSplitters(unittest.TestCase):
    def setUp(self):
        self.num_drugs = 20
        self.pairs = [(i, j) for i in range(self.num_drugs) for j in range(i + 1, self.num_drugs)]
        self.labels = [1 if (i + j) % 2 == 0 else 0 for i, j in self.pairs]

    def test_random_pair_split(self):
        splits = random_pair_split(self.pairs, self.labels, train_ratio=0.8, val_ratio=0.1, seed=42)
        train_p, train_l = splits["train"]
        val_p, val_l = splits["val"]
        test_p, test_l = splits["test"]

        total = len(train_p) + len(val_p) + len(test_p)
        self.assertEqual(total, len(self.pairs))
        self.assertGreater(len(train_p), len(test_p))

    def test_drug_disjoint_split_zero_leakage(self):
        splits = drug_disjoint_split(self.num_drugs, self.pairs, self.labels, train_ratio=0.7, val_ratio=0.15, seed=42)
        drug_sets = splits["drug_sets"]
        train_drugs = drug_sets["train"]
        test_drugs = drug_sets["test"]

        # Assert zero leakage
        self.assertTrue(verify_zero_leakage(train_drugs, test_drugs))
        self.assertEqual(len(train_drugs.intersection(test_drugs)), 0)

        # Assert test pairs contain ONLY test drugs
        for u, v in splits["test"][0]:
            self.assertIn(u, test_drugs)
            self.assertIn(v, test_drugs)


if __name__ == "__main__":
    unittest.main()

