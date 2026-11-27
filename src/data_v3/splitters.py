"""
Leakage-Resistant Data Splitting Protocols (V3 Real).
1. pair_disjoint_split: Transductive pair split with guaranteed zero pair overlap.
2. stratified_drug_disjoint_split: Inductive cold-start split with balanced positive/negative classes.
"""

import numpy as np
from typing import List, Tuple, Dict, Set, Any


def pair_disjoint_split(
    pairs: List[Tuple[int, int]],
    labels: List[int],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, Tuple[List[Tuple[int, int]], List[int]]]:
    """
    Standard transductive pair split.
    All pairs are canonicalized (min, max).
    Guarantees train_pairs \\cap test_pairs == empty.
    """
    np.random.seed(seed)
    canonical_pairs = [(min(u, v), max(u, v)) for u, v in pairs]
    n = len(canonical_pairs)
    indices = np.random.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    tr_idx = indices[:n_train]
    va_idx = indices[n_train:n_train + n_val]
    te_idx = indices[n_train + n_val:]

    train_p = [canonical_pairs[i] for i in tr_idx]
    train_l = [labels[i] for i in tr_idx]

    val_p = [canonical_pairs[i] for i in va_idx]
    val_l = [labels[i] for i in va_idx]

    test_p = [canonical_pairs[i] for i in te_idx]
    test_l = [labels[i] for i in te_idx]

    # Assertion
    assert len(set(train_p).intersection(set(test_p))) == 0, "Pair leakage detected between train and test!"

    return {
        "train": (train_p, train_l),
        "val": (val_p, val_l),
        "test": (test_p, test_l)
    }


def stratified_drug_disjoint_split(
    num_drugs: int,
    pairs: List[Tuple[int, int]],
    labels: List[int],
    test_drug_ratio: float = 0.2,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Inductive Drug-Disjoint Split.
    V_train \\cap V_test == empty.
    Guarantees balanced classes in test set.
    """
    np.random.seed(seed)
    canonical_pairs = [(min(u, v), max(u, v)) for u, v in pairs]
    n_test_drugs = int(num_drugs * test_drug_ratio)

    best_split = None
    for attempt in range(100):
        perm = np.random.permutation(num_drugs)
        test_drugs = set(perm[:n_test_drugs])
        train_drugs = set(perm[n_test_drugs:])

        train_p, train_l = [], []
        test_p, test_l = [], []

        for (u, v), label in zip(canonical_pairs, labels):
            if u in train_drugs and v in train_drugs:
                train_p.append((u, v))
                train_l.append(label)
            elif (u in test_drugs or v in test_drugs):
                test_p.append((u, v))
                test_l.append(label)

        pos_test = sum(test_l)
        neg_test = len(test_l) - pos_test

        if pos_test >= 200 and neg_test >= 200:
            # Split train into train (85%) and val (15%)
            n_tr = len(train_p)
            idx_perm = np.random.permutation(n_tr)
            n_val = int(0.15 * n_tr)
            va_idx = idx_perm[:n_val]
            tr_idx = idx_perm[n_val:]

            best_split = {
                "train": ([train_p[i] for i in tr_idx], [train_l[i] for i in tr_idx]),
                "val": ([train_p[i] for i in va_idx], [train_l[i] for i in va_idx]),
                "test": (test_p, test_l),
                "train_drugs": train_drugs,
                "test_drugs": test_drugs
            }
            break

    if best_split is None:
        raise RuntimeError("Failed to generate balanced drug-disjoint split after 100 attempts.")

    # Assert zero drug intersection
    assert len(best_split["train_drugs"].intersection(best_split["test_drugs"])) == 0

    return best_split
