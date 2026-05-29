from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk


DEFAULT_ID_COLUMNS = {
    "id",
    "compound_id",
    "molecule_id",
    "inchi",
    "inchikey",
    "split",
}


def load_openadmet(path: str | Path = "data/raw/openadmet_expansionrx") -> pd.DataFrame:
    ds = load_from_disk(str(path))
    frames = []
    for split in ds.keys():
        frame = ds[split].to_pandas()
        if "split" not in frame.columns:
            frame["split"] = split
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["split"] = df["split"].astype(str).str.lower()
    return df


def detect_smiles_column(df: pd.DataFrame) -> str:
    candidates = ["smiles", "SMILES", "canonical_smiles", "mol_smiles", "molecule_smiles"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not detect SMILES column. Columns: {df.columns.tolist()}")


def detect_task_columns(
    df: pd.DataFrame,
    smiles_col: str,
    min_non_null: int = 100,
    excluded: set[str] | None = None,
) -> list[str]:
    excluded_cols = set(DEFAULT_ID_COLUMNS)
    excluded_cols.add(smiles_col)
    if excluded:
        excluded_cols.update(excluded)

    task_cols: list[str] = []
    for col in df.columns:
        if col in excluded_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if int(df[col].notna().sum()) >= min_non_null:
                task_cols.append(col)
    return task_cols


def ensure_train_test_split(
    df: pd.DataFrame,
    seed: int = 0,
    test_fraction: float = 0.2,
    use_provided_split: bool = True,
) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    if use_provided_split and "split" in df.columns:
        split = df["split"].astype(str).str.lower()
        has_train = (split == "train").any()
        has_test = (split == "test").any()
        if has_train and has_test:
            df["split"] = split
            return df

    rng = np.random.default_rng(seed)
    split = np.full(len(df), "train", dtype=object)
    n_test = max(1, int(round(len(df) * test_fraction)))
    test_idx = rng.choice(np.arange(len(df)), size=n_test, replace=False)
    split[test_idx] = "test"
    df["split"] = split
    return df


def save_processed(
    df: pd.DataFrame,
    x: np.ndarray,
    task_cols: list[str],
    out_dir: str | Path,
    n_bits: int,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "openadmet.parquet", index=False)
    np.save(out / f"morgan_{n_bits}.npy", x)
    with (out / "tasks.json").open("w", encoding="utf-8") as f:
        json.dump({"tasks": task_cols}, f, indent=2, sort_keys=True)


def load_processed(data_dir: str | Path, n_bits: int) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    processed = Path(data_dir) / "processed"
    df = pd.read_parquet(processed / "openadmet.parquet")
    x = np.load(processed / f"morgan_{n_bits}.npy")
    with (processed / "tasks.json").open("r", encoding="utf-8") as f:
        tasks = json.load(f)["tasks"]
    return df.reset_index(drop=True), x.astype(np.float32), list(tasks)
