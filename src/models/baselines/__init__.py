"""Baseline models module."""
from .mlp import BaselineMLP
from .gcn import BaselineGCN
from .gat import BaselineGAT

__all__ = ["BaselineMLP", "BaselineGCN", "BaselineGAT"]

