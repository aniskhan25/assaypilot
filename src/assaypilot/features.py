from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from tqdm import tqdm


def smiles_to_morgan(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def featurize_dataframe(
    df: pd.DataFrame,
    smiles_col: str,
    radius: int = 2,
    n_bits: int = 2048,
) -> tuple[pd.DataFrame, np.ndarray]:
    features = []
    valid_idx = []
    for i, smiles in tqdm(enumerate(df[smiles_col].values), total=len(df), desc="Morgan fingerprints"):
        x = smiles_to_morgan(smiles, radius=radius, n_bits=n_bits)
        if x is not None:
            features.append(x)
            valid_idx.append(i)
    if not features:
        raise ValueError("No valid SMILES strings could be featurized.")
    x = np.stack(features).astype(np.float32)
    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    return df_valid, x

