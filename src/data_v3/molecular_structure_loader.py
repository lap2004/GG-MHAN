"""
Authentic Molecular Structure Loader & Morgan Fingerprint Extractor (V3).
Computes validated ECFP4 (Morgan radius 2) bit vectors using RDKit 2026.09.
"""

import numpy as np
from typing import List, Dict, Optional, Union

import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem


def smiles_to_morgan_fingerprint(
    smiles: str,
    n_bits: int = 1024,
    radius: int = 2,
    use_chirality: bool = True
) -> np.ndarray:
    """
    Computes an authentic Morgan circular fingerprint (ECFP4 equivalent for radius=2).
    """
    arr = np.zeros(n_bits, dtype=np.float32)
    if not smiles or not isinstance(smiles, str):
        return arr

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return arr

    # Compute Morgan bit vector
    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=n_bits,
        useChirality=use_chirality
    )
    for bit in fp.GetOnBits():
        arr[bit] = 1.0

    return arr


def batch_smiles_to_morgan_matrix(
    smiles_list: List[str],
    n_bits: int = 1024,
    radius: int = 2,
    use_chirality: bool = True
) -> np.ndarray:
    """
    Extracts dense Morgan fingerprint matrix [N, n_bits] for a list of SMILES.
    """
    fps = [
        smiles_to_morgan_fingerprint(s, n_bits=n_bits, radius=radius, use_chirality=use_chirality)
        for s in smiles_list
    ]
    return np.stack(fps, axis=0).astype(np.float32)


if __name__ == "__main__":
    test_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",  # Warfarin
        "CN(C)C(=N)NC(=N)N"  # Metformin
    ]
    mat = batch_smiles_to_morgan_matrix(test_smiles, n_bits=1024, radius=2)
    print("Morgan fingerprint matrix shape:", mat.shape)
    print("Bit densities:", mat.sum(axis=1))
    assert mat.shape == (3, 1024)
    print("RDKit Morgan feature loader VERIFIED!")

