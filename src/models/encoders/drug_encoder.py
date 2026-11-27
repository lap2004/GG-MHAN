"""
Drug representation encoder module.
Projects raw molecular fingerprints or graph embeddings into a latent representation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DrugMolecularEncoder(nn.Module):
    """
    Encodes molecular fingerprints (e.g., Morgan/ECFP bit vectors) into latent embedding space.
    Employs GELU activation, LayerNorm, and Dropout for regularization.
    """
    def __init__(
        self,
        in_dim: int = 256,
        hidden_dim: int = 128,
        out_dim: int = 128,
        dropout: float = 0.2
    ):
        super(DrugMolecularEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [..., in_dim]
        returns: [..., out_dim]
        """
        return self.net(x)

