#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assaypilot.data import load_processed
from assaypilot.utils import ensure_dir, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    n_bits = int(cfg["fingerprint"]["n_bits"])
    _, _, tasks = load_processed(cfg["data_dir"], n_bits)
    max_targets = cfg["benchmark"].get("max_target_tasks")
    if max_targets is not None:
        tasks = tasks[: int(max_targets)]

    rows = []
    experiment_id = 0
    for target_task in tasks:
        for n_shot in cfg["benchmark"]["n_shots"]:
            for seed in cfg["benchmark"]["seeds"]:
                rows.append(
                    {
                        "experiment_id": experiment_id,
                        "target_task": target_task,
                        "n_shot": int(n_shot),
                        "seed": int(seed),
                    }
                )
                experiment_id += 1
    out = Path(args.out)
    ensure_dir(out.parent)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} grid rows to {out}")


if __name__ == "__main__":
    main()

