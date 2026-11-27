"""
Relational knowledge graph feature extraction and topological bias modeling.
Constructs adjacency matrices, multi-relational graphs, and relation-guided attention bias B(R).
"""

import numpy as np
import torch
import networkx as nx
from typing import List, Tuple, Dict, Optional


def build_relational_bias_matrix(
    num_drugs: int,
    edge_list: List[Tuple[int, int, int]],
    num_relations: int,
    max_path_len: int = 4,
    decay_rate: float = 0.5
) -> np.ndarray:
    """
    Constructs a relation-aware topological bias matrix B of shape [num_drugs, num_drugs, num_relations + 1].
    Channel 0..num_relations-1: Direct edge indicators weighted by relation type.
    Channel num_relations: Decayed shortest path distance encoding exp(-lambda * dist).
    """
    bias_matrix = np.zeros((num_drugs, num_drugs, num_relations + 1), dtype=np.float32)

    # Initialize graph for shortest paths
    G = nx.Graph()
    G.add_nodes_from(range(num_drugs))

    for u, v, r in edge_list:
        if 0 <= u < num_drugs and 0 <= v < num_drugs:
            G.add_edge(u, v)
            if 0 <= r < num_relations:
                bias_matrix[u, v, r] = 1.0
                bias_matrix[v, u, r] = 1.0

    # Compute shortest path distance bias
    # dist(i, j) = 1 -> exp(-decay * 1); unreachable -> 0
    path_lengths = dict(nx.all_pairs_shortest_path_length(G, cutoff=max_path_len))
    for u, targets in path_lengths.items():
        for v, dist in targets.items():
            if u != v and dist <= max_path_len:
                bias_val = float(np.exp(-decay_rate * dist))
                bias_matrix[u, v, num_relations] = bias_val
                bias_matrix[v, u, num_relations] = bias_val

    return bias_matrix


def extract_subgraph_relational_bias(
    full_bias_matrix: np.ndarray,
    drug_indices: List[int]
) -> np.ndarray:
    """
    Extracts a sub-bias matrix for a specific medication set [K, K, channels].
    drug_indices: list of global drug IDs in the medication set.
    """
    sub_bias = full_bias_matrix[np.ix_(drug_indices, drug_indices)]
    return sub_bias.astype(np.float32)

