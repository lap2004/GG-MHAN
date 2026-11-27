"""
Visualization Utilities for Desktop Application.
Generates NetworkX drug interaction network graphs and interaction heatmaps.
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns
from typing import List, Dict, Any


def plot_interaction_network(
    selected_drugs: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    probability_threshold: float = 0.5
) -> plt.Figure:
    """
    Renders an interactive NetworkX graph of the selected medication regimen.
    Nodes: Drugs with class-based colors.
    Edges: Predicted interactions, with width and color mapped to model probability.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    G = nx.Graph()

    # Add nodes
    for d in selected_drugs:
        G.add_node(d["name"], drug_class=d.get("class", "Other"))

    # Add edges from results
    for r in results:
        prob = r["predicted_probability"]
        if prob >= probability_threshold:
            G.add_edge(r["drug_a_name"], r["drug_b_name"], weight=prob)

    pos = nx.spring_layout(G, seed=42, k=0.8)

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_color="#00668B",
        node_size=1600,
        alpha=0.9,
        ax=ax
    )

    # Draw labels
    nx.draw_networkx_labels(
        G, pos,
        font_size=9,
        font_color="white",
        font_weight="bold",
        ax=ax
    )

    # Draw edges
    edges = G.edges(data=True)
    if edges:
        weights = [e[2]["weight"] * 4 for e in edges]
        edge_colors = [plt.cm.Reds(e[2]["weight"]) for e in edges]
        nx.draw_networkx_edges(
            G, pos,
            width=weights,
            edge_color=edge_colors,
            alpha=0.8,
            ax=ax
        )
        edge_labels = { (u, v): f"{d['weight']:.2f}" for u, v, d in edges }
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8, ax=ax)

    ax.set_title(
        f"Medication Interaction Network (Edges: Prob >= {probability_threshold:.2f})",
        fontsize=11,
        fontweight="bold"
    )
    ax.axis("off")
    plt.tight_layout()
    return fig


def plot_interaction_matrix(
    selected_drugs: List[Dict[str, Any]],
    results: List[Dict[str, Any]]
) -> plt.Figure:
    """
    Renders an n x n symmetric interaction probability heatmap matrix.
    """
    n = len(selected_drugs)
    names = [d["name"] for d in selected_drugs]
    matrix = np.zeros((n, n), dtype=np.float32)

    name_to_idx = {name: idx for idx, name in enumerate(names)}

    for r in results:
        u = name_to_idx[r["drug_a_name"]]
        v = name_to_idx[r["drug_b_name"]]
        prob = r["predicted_probability"]
        matrix[u, v] = prob
        matrix[v, u] = prob

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=names,
        yticklabels=names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Predicted Interaction Probability"},
        ax=ax
    )
    ax.set_title("Pairwise Interaction Probability Matrix", fontsize=11, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    return fig

