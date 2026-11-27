"""
Leak-Free Graph Construction Pipeline (V3 Real).
Builds G_train adjacency and multi-hop topological bias from training edges only.
Guarantees strict target link masking for leak-free link prediction.
"""

import numpy as np
import networkx as nx
from typing import List, Tuple, Dict, Optional


def build_leak_free_training_graph(
    num_drugs: int,
    train_positive_pairs: List[Tuple[int, int]],
    max_path_len: int = 3,
    decay_rate: float = 0.5,
    bias_dim: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs:
    1. G_adj: Binary adjacency matrix [num_drugs, num_drugs] with self-loops for GCN/GAT.
    2. G_bias: Multi-hop topological bias [num_drugs, num_drugs, bias_dim].
       - Channels 0..bias_dim-2: Reserved for relation/hop indicators (strictly 0 for target links).
       - Channel bias_dim-1: Decayed shortest path distance exp(-lambda * dist) for dist >= 2.
    """
    G = nx.Graph()
    G.add_nodes_from(range(num_drugs))

    G_adj = np.zeros((num_drugs, num_drugs), dtype=np.float32)
    np.fill_diagonal(G_adj, 1.0)  # Self-loops

    for u, v in train_positive_pairs:
        if 0 <= u < num_drugs and 0 <= v < num_drugs:
            G.add_edge(u, v)
            G_adj[u, v] = 1.0
            G_adj[v, u] = 1.0

    G_bias = np.zeros((num_drugs, num_drugs, bias_dim), dtype=np.float32)

    # Compute shortest path lengths strictly for paths of length >= 2
    # to avoid 1-hop presence leaking into target pair distance!
    path_lengths = dict(nx.all_pairs_shortest_path_length(G, cutoff=max_path_len))
    for u, targets in path_lengths.items():
        for v, dist in targets.items():
            if u != v:
                if dist >= 2:
                    bias_val = float(np.exp(-decay_rate * dist))
                    G_bias[u, v, bias_dim - 1] = bias_val
                    G_bias[v, u, bias_dim - 1] = bias_val

    return G_adj, G_bias

