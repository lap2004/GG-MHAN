"""
Data splitting protocols for DDI prediction.
Provides Random Pair Split (transductive) and Drug-Disjoint Split (cold-start inductive).
Guarantees mathematical leakage prevention.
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
    """
    Standard transductive pair split.
    Splits interaction pairs randomly into train, validation, and test.
    """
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


def drug_disjoint_split(
    num_drugs: int,
    pairs: List[Tuple[int, int]],
    labels: List[int],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, Tuple[List[Tuple[int, int]], List[int]]]:
    """
    Inductive Drug-Disjoint (Cold-Start) Split.
    The set of drug entities is partitioned into disjoint subsets:
    V_train, V_val, V_test such that V_train \\cap V_test = \\emptyset.
    Only pairs where both drugs belong to V_train are placed in train.
    Only pairs where both drugs belong to V_val are placed in val.
    Only pairs where both drugs belong to V_test are placed in test.
    """
    np.random.seed(seed)
    all_drugs = np.random.permutation(num_drugs)

    n_train_drugs = int(num_drugs * train_ratio)
    n_val_drugs = int(num_drugs * val_ratio)

    train_drugs = set(all_drugs[:n_train_drugs])
    val_drugs = set(all_drugs[n_train_drugs:n_train_drugs + n_val_drugs])
    test_drugs = set(all_drugs[n_train_drugs + n_val_drugs:])

    train_pairs, train_labels = [], []
    val_pairs, val_labels = [], []
    test_pairs, test_labels = [], []

    for (u, v), label in zip(pairs, labels):
        if u in train_drugs and v in train_drugs:
            train_pairs.append((u, v))
            train_labels.append(label)
        elif u in val_drugs and v in val_drugs:
            val_pairs.append((u, v))
            val_labels.append(label)
        elif u in test_drugs and v in test_drugs:
            test_pairs.append((u, v))
            test_labels.append(label)

    return {
        "train": (train_pairs, train_labels),
        "val": (val_pairs, val_labels),
        "test": (test_pairs, test_labels),
        "drug_sets": {
            "train": train_drugs,
            "val": val_drugs,
            "test": test_drugs
        }
    }


def verify_zero_leakage(
    train_drugs: Set[int],
    test_drugs: Set[int]
) -> bool:
    """
    Asserts zero overlap between training and testing drug vocabularies.
    """
    intersection = train_drugs.intersection(test_drugs)
    if len(intersection) > 0:
        raise ValueError(f"CRITICAL LEAKAGE DETECTED! {len(intersection)} overlapping drugs found.")
    return True

