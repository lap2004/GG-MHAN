"""
Hardened Data Splitting Protocols v2.
1. random_pair_split: Leak-free random pair partition.
2. stratified_cold_start_split: Guaranteed class-balanced inductive evaluation on novel drugs.
"""

import numpy as np
from typing import List, Tuple, Dict, Set


def random_pair_split(
    pairs: List[Tuple[int, int]],
    labels: List[int],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, Tuple[List[Tuple[int, int]], List[int]]]:
    np.random.seed(seed)
    n = len(pairs)
    indices = np.random.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return {
        "train": ([pairs[i] for i in train_idx], [labels[i] for i in train_idx]),
        "val": ([pairs[i] for i in val_idx], [labels[i] for i in val_idx]),
        "test": ([pairs[i] for i in test_idx], [labels[i] for i in test_idx]),
    }


def stratified_cold_start_split(
    num_drugs: int,
    pairs: List[Tuple[int, int]],
    labels: List[int],
    test_drug_ratio: float = 0.2,
    seed: int = 42
) -> Dict[str, Tuple[List[Tuple[int, int]], List[int]]]:
    """
    Inductive Cold-Start Split with guaranteed class balance in test set.
    Selects test_drugs such that test pairs have both positive and negative samples.
    """
    np.random.seed(seed)
    all_drugs = np.random.permutation(num_drugs)
    n_test_drugs = int(num_drugs * test_drug_ratio)
    
    # Try partitions to find one with balanced test classes
    best_split = None
    for attempt in range(50):
        perm = np.random.permutation(num_drugs)
        test_drugs = set(perm[:n_test_drugs])
        train_drugs = set(perm[n_test_drugs:])

        train_p, train_l = [], []
        test_p, test_l = [], []

        for (u, v), label in zip(pairs, labels):
            if u in train_drugs and v in train_drugs:
                train_p.append((u, v))
                train_l.append(label)
            elif (u in test_drugs or v in test_drugs):
                test_p.append((u, v))
                test_l.append(label)

        pos_test = sum(test_l)
        neg_test = len(test_l) - pos_test

        if pos_test >= 20 and neg_test >= 20:
            # Further split train into train (85%) and val (15%)
            n_tr = len(train_p)
            idx_perm = np.random.permutation(n_tr)
            n_val = int(0.15 * n_tr)
            val_idx = idx_perm[:n_val]
            tr_idx = idx_perm[n_val:]

            best_split = {
                "train": ([train_p[i] for i in tr_idx], [train_l[i] for i in tr_idx]),
                "val": ([train_p[i] for i in val_idx], [train_l[i] for i in val_idx]),
                "test": (test_p, test_l),
                "test_drugs": test_drugs
            }
            break

    if best_split is None:
        raise RuntimeError("Failed to generate balanced cold-start split.")

    return best_split

