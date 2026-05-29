#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assaypilot.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", default="outputs/summary.csv")
    args = parser.parse_args()

    result_dir = Path(args.results)
    files = sorted(result_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV result files found in {result_dir}")

    raw = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    out = Path(args.out)
    ensure_dir(out.parent)
    raw_out = out.with_name(out.stem + "_raw_combined.csv")
    raw.to_csv(raw_out, index=False)

    ok = raw[raw["status"] == "ok"].copy()
    if ok.empty:
        raise ValueError("No successful experiment rows found.")

    group_cols = ["target_task", "n_shot", "method"]
    metric_cols = [col for col in ["rmse", "mae", "r2", "spearman"] if col in ok.columns]
    summary = ok.groupby(group_cols)[metric_cols].agg(["mean", "std", "count"]).reset_index()
    summary.columns = [
        "_".join([str(part) for part in col if part != ""]).strip("_")
        for col in summary.columns.to_flat_index()
    ]

    ok["rank"] = ok.groupby(["target_task", "n_shot", "seed"])["rmse"].rank(method="average")
    ranks = (
        ok.groupby(group_cols)["rank"]
        .agg(rank_mean="mean", rank_std="std", rank_count="count")
        .reset_index()
    )
    summary = summary.merge(ranks, on=group_cols, how="left")
    summary.to_csv(out, index=False)

    pivot = ok.pivot_table(
        index=["target_task", "n_shot", "seed"],
        columns="method",
        values="rmse",
        aggfunc="mean",
    )
    interpretation = {}
    for lhs, rhs in [("agent", "all"), ("agent", "none"), ("agent", "random")]:
        if lhs in pivot.columns and rhs in pivot.columns:
            valid = pivot[[lhs, rhs]].dropna()
            key = f"{lhs}_beats_{rhs}_rate"
            interpretation[key] = float((valid[lhs] < valid[rhs]).mean()) if len(valid) else None
            interpretation[f"{key}_n"] = int(len(valid))

    with out.with_name("interpretation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(interpretation, f, indent=2, sort_keys=True)

    print(f"Wrote summary to {out}")
    print(f"Wrote combined raw results to {raw_out}")
    print(json.dumps(interpretation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

