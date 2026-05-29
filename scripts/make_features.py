#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assaypilot.data import (
    detect_smiles_column,
    detect_task_columns,
    ensure_train_test_split,
    load_openadmet,
    save_processed,
)
from assaypilot.features import featurize_dataframe
from assaypilot.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    data_dir = Path(cfg["data_dir"])
    raw_path = data_dir / "raw" / "openadmet_expansionrx"
    processed_path = data_dir / "processed"
    fp_cfg = cfg["fingerprint"]
    bench_cfg = cfg["benchmark"]

    df = load_openadmet(raw_path)
    smiles_col = detect_smiles_column(df)
    task_cols = detect_task_columns(
        df,
        smiles_col,
        min_non_null=int(bench_cfg.get("min_task_labels", 100)),
    )
    if not task_cols:
        raise ValueError("No numeric assay task columns detected.")

    df = ensure_train_test_split(
        df,
        seed=int(bench_cfg.get("split_seed", 0)),
        test_fraction=float(bench_cfg.get("test_fraction", 0.2)),
        use_provided_split=bool(bench_cfg.get("use_provided_split", True)),
    )
    df, x = featurize_dataframe(
        df,
        smiles_col=smiles_col,
        radius=int(fp_cfg["radius"]),
        n_bits=int(fp_cfg["n_bits"]),
    )
    save_processed(df, x, task_cols, processed_path, n_bits=int(fp_cfg["n_bits"]))
    print(f"Saved {len(df)} featurized molecules and {len(task_cols)} tasks to {processed_path}")
    for task in task_cols:
        print(f"  {task}: {int(df[task].notna().sum())} labels")


if __name__ == "__main__":
    main()
