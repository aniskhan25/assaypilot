from __future__ import annotations

import numpy as np
import pandas as pd


def make_fewshot_split(
    df: pd.DataFrame,
    target_task: str,
    n_shot: int,
    seed: int,
    val_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]
    labeled_train = train_df[train_df[target_task].notna()]
    if len(labeled_train) < n_shot + 1:
        raise ValueError(
            f"Task {target_task} has {len(labeled_train)} train labels, "
            f"which is insufficient for n_shot={n_shot}."
        )

    support = labeled_train.sample(n=n_shot, random_state=seed)
    remaining = labeled_train.drop(index=support.index)
    n_val = min(val_size, max(20, len(remaining) // 5), len(remaining))
    val = remaining.sample(n=n_val, random_state=seed + 1000)
    test = test_df[test_df[target_task].notna()]
    if len(test) == 0:
        raise ValueError(f"Task {target_task} has no test labels.")
    return (
        support.index.to_numpy(dtype=int),
        val.index.to_numpy(dtype=int),
        test.index.to_numpy(dtype=int),
    )
