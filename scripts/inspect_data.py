#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assaypilot.data import detect_smiles_column, detect_task_columns, load_openadmet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/openadmet_expansionrx")
    parser.add_argument("--min-non-null", type=int, default=100)
    args = parser.parse_args()

    df = load_openadmet(args.data)
    smiles_col = detect_smiles_column(df)
    task_cols = detect_task_columns(df, smiles_col, min_non_null=args.min_non_null)
    print(f"rows: {len(df)}")
    print(f"columns: {df.columns.tolist()}")
    print(f"smiles_col: {smiles_col}")
    print(f"splits:\n{df['split'].value_counts(dropna=False).to_string()}")
    print("tasks:")
    for task in task_cols:
        print(f"  {task}: {int(df[task].notna().sum())} labels")


if __name__ == "__main__":
    main()

