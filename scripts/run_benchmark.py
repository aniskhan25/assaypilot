#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assaypilot.data import load_processed
from assaypilot.selectors import random_subset, select_tasks_agent
from assaypilot.splits import make_fewshot_split
from assaypilot.train import run_one_experiment
from assaypilot.utils import append_jsonl, ensure_dir, load_config


def append_result(path: Path, row: dict) -> None:
    ensure_dir(path.parent)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def iter_grid(cfg: dict, tasks: list[str], grid_path: str | None, array_id: int | None):
    if grid_path:
        grid = pd.read_csv(grid_path)
        if array_id is not None:
            grid = grid[grid["experiment_id"] == array_id]
            if grid.empty:
                raise ValueError(f"No grid row found for array id {array_id}")
        for row in grid.to_dict("records"):
            yield row["target_task"], int(row["n_shot"]), int(row["seed"]), int(row["experiment_id"])
        return

    max_targets = cfg["benchmark"].get("max_target_tasks")
    if max_targets is not None:
        tasks = tasks[: int(max_targets)]
    experiment_id = 0
    for target_task in tasks:
        for n_shot in cfg["benchmark"]["n_shots"]:
            for seed in cfg["benchmark"]["seeds"]:
                yield target_task, int(n_shot), int(seed), experiment_id
                experiment_id += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--grid", default=None)
    parser.add_argument("--array-id", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["output_dir"])
    result_name = f"results_{args.array_id}.csv" if args.array_id is not None else "results.csv"
    ranking_name = f"rankings_{args.array_id}.jsonl" if args.array_id is not None else "rankings.jsonl"
    result_path = output_dir / "results_raw" / result_name
    ranking_path = output_dir / "rankings" / ranking_name

    df, x, task_cols = load_processed(cfg["data_dir"], int(cfg["fingerprint"]["n_bits"]))
    methods = cfg.get("methods", ["none", "all", "random", "agent"])
    agent_cfg = cfg.get("agent", {})
    random_cfg = cfg.get("random", {})

    for target_task, n_shot, seed, experiment_id in iter_grid(cfg, task_cols, args.grid, args.array_id):
        source_tasks = [task for task in task_cols if task != target_task]
        print(f"experiment={experiment_id} target={target_task} n_shot={n_shot} seed={seed}")
        try:
            support_idx, val_idx, test_idx = make_fewshot_split(
                df,
                target_task=target_task,
                n_shot=n_shot,
                seed=seed,
                val_size=int(cfg["benchmark"].get("val_size", 128)),
            )
        except ValueError as exc:
            append_result(
                result_path,
                {
                    "experiment_id": experiment_id,
                    "target_task": target_task,
                    "n_shot": n_shot,
                    "seed": seed,
                    "method": "split_failed",
                    "selected_tasks": "[]",
                    "status": "failed",
                    "error": str(exc),
                },
            )
            print(f"Skipping failed split: {exc}")
            continue

        selected, ranking = select_tasks_agent(
            df,
            x,
            target_task=target_task,
            source_tasks=source_tasks,
            support_idx=support_idx,
            k=int(agent_cfg.get("k", 3)),
            weights=agent_cfg.get("weights"),
            min_overlap_for_corr=int(agent_cfg.get("min_overlap_for_corr", 5)),
            max_source_for_chem=int(agent_cfg.get("max_source_for_chem", 2000)),
            seed=seed,
        )
        selected_tasks = [str(row["source_task"]) for row in selected]
        append_jsonl(
            ranking_path,
            [
                {
                    "experiment_id": experiment_id,
                    "target_task": target_task,
                    "n_shot": n_shot,
                    "seed": seed,
                    "ranking": ranking,
                }
            ],
        )

        method_tasks = {
            "none": [],
            "all": source_tasks,
            "random": random_subset(source_tasks, k=int(random_cfg.get("k", 3)), seed=seed),
            "agent": selected_tasks,
        }

        for method in methods:
            pretrain_tasks = method_tasks[method]
            result = run_one_experiment(
                x=x,
                df=df,
                target_task=target_task,
                pretrain_tasks=pretrain_tasks,
                support_idx=support_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                config=cfg,
                seed=seed,
            )
            row = {
                "experiment_id": experiment_id,
                "target_task": target_task,
                "n_shot": n_shot,
                "seed": seed,
                "method": method,
                "selected_tasks": json.dumps(pretrain_tasks),
                "status": "ok",
                "error": "",
                "pretrain_loss": result.pretrain_loss,
                "finetune_loss": result.finetune_loss,
                "n_pretrain_examples": result.n_pretrain_examples,
                **result.metrics,
            }
            append_result(result_path, row)
            print(f"  {method}: rmse={result.metrics['rmse']:.4f}")


if __name__ == "__main__":
    main()
