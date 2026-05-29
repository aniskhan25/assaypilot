#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assaypilot.utils import ensure_dir


METHOD_ORDER = ["none", "all", "random", "agent"]


def load_raw_from_summary(summary_path: Path) -> pd.DataFrame | None:
    raw_combined = summary_path.with_name(summary_path.stem + "_raw_combined.csv")
    if raw_combined.exists():
        return pd.read_csv(raw_combined)
    result_dir = summary_path.parent / "results_raw"
    if result_dir.exists():
        files = sorted(result_dir.glob("*.csv"))
        if files:
            return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    return None


def plot_fewshot_curves(summary: pd.DataFrame, outdir: Path) -> None:
    sns.set_theme(style="whitegrid")
    data = summary.copy()
    g = sns.relplot(
        data=data,
        x="n_shot",
        y="rmse_mean",
        hue="method",
        hue_order=METHOD_ORDER,
        col="target_task",
        col_wrap=3,
        kind="line",
        marker="o",
        facet_kws={"sharey": False},
        height=3.0,
    )
    g.set_axis_labels("Target labels", "Standardized RMSE")
    g.set_titles("{col_name}")
    g.figure.tight_layout()
    g.figure.savefig(outdir / "fewshot_curves.png", dpi=200)
    plt.close(g.figure)


def plot_average_rank(summary: pd.DataFrame, outdir: Path) -> None:
    rank_data = (
        summary.groupby("method", as_index=False)["rank_mean"]
        .mean()
        .sort_values("rank_mean")
    )
    plt.figure(figsize=(6, 4))
    sns.barplot(data=rank_data, x="method", y="rank_mean", order=rank_data["method"].tolist())
    plt.xlabel("")
    plt.ylabel("Average rank lower is better")
    plt.tight_layout()
    plt.savefig(outdir / "average_rank.png", dpi=200)
    plt.close()


def plot_selection_heatmap(raw: pd.DataFrame | None, outdir: Path) -> None:
    if raw is None or "selected_tasks" not in raw.columns:
        return
    agent = raw[(raw["status"] == "ok") & (raw["method"] == "agent")].copy()
    rows = []
    for _, row in agent.iterrows():
        selected = json.loads(row["selected_tasks"])
        for source in selected:
            rows.append({"target_task": row["target_task"], "source_task": source, "selected": 1})
    if not rows:
        return
    counts = pd.DataFrame(rows).groupby(["target_task", "source_task"]).size()
    totals = agent.groupby("target_task").size()
    heat = counts.div(totals, level="target_task").unstack(fill_value=0.0)
    plt.figure(figsize=(max(7, 0.5 * len(heat.columns)), max(4, 0.4 * len(heat.index))))
    sns.heatmap(heat, cmap="viridis", vmin=0, vmax=1)
    plt.xlabel("Source task")
    plt.ylabel("Target task")
    plt.tight_layout()
    plt.savefig(outdir / "task_selection_heatmap.png", dpi=200)
    plt.close()


def plot_negative_transfer(raw: pd.DataFrame | None, outdir: Path) -> None:
    if raw is None:
        return
    ok = raw[raw["status"] == "ok"].copy()
    pivot = ok.pivot_table(
        index=["target_task", "n_shot", "seed"],
        columns="method",
        values="rmse",
        aggfunc="mean",
    )
    if "agent" not in pivot.columns or "all" not in pivot.columns:
        return
    valid = pivot.dropna(subset=["agent", "all"]).copy()
    if valid.empty:
        return
    valid["all_minus_agent"] = valid["all"] - valid["agent"]
    if valid["all_minus_agent"].max() <= 0:
        return
    target_idx = valid["all_minus_agent"].idxmax()
    target_task, n_shot, seed = target_idx
    subset = ok[
        (ok["target_task"] == target_task)
        & (ok["n_shot"] == n_shot)
        & (ok["seed"] == seed)
        & (ok["method"].isin(METHOD_ORDER))
    ].copy()
    subset["method"] = pd.Categorical(subset["method"], categories=METHOD_ORDER, ordered=True)
    subset = subset.sort_values("method")

    plt.figure(figsize=(6, 4))
    sns.barplot(data=subset, x="method", y="rmse")
    plt.xlabel("")
    plt.ylabel("Standardized RMSE")
    plt.title(f"{target_task}, {n_shot} labels, seed {seed}")
    plt.tight_layout()
    plt.savefig(outdir / "negative_transfer_case.png", dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--outdir", default=None)
    args = parser.parse_args()

    summary_path = Path(args.summary)
    outdir = Path(args.outdir) if args.outdir else summary_path.parent / "plots"
    ensure_dir(outdir)
    summary = pd.read_csv(summary_path)
    raw = load_raw_from_summary(summary_path)

    plot_fewshot_curves(summary, outdir)
    plot_average_rank(summary, outdir)
    plot_selection_heatmap(raw, outdir)
    plot_negative_transfer(raw, outdir)
    print(f"Wrote plots to {outdir}")


if __name__ == "__main__":
    main()
