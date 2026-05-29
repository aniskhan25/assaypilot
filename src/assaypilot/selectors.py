from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def label_correlation_score(
    df: pd.DataFrame,
    source_task: str,
    target_task: str,
    support_idx: np.ndarray,
    min_overlap: int = 5,
) -> float:
    sub = df.loc[support_idx, [source_task, target_task]].dropna()
    if len(sub) < min_overlap:
        return 0.0
    corr = spearmanr(sub[source_task], sub[target_task]).correlation
    if corr is None or np.isnan(corr):
        return 0.0
    return abs(float(corr))


def tanimoto_binary_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    inter = a @ b.T
    a_sum = a.sum(axis=1, keepdims=True)
    b_sum = b.sum(axis=1, keepdims=True).T
    union = a_sum + b_sum - inter
    return inter / np.maximum(union, 1.0)


def chemical_overlap_score(
    x: np.ndarray,
    df: pd.DataFrame,
    source_task: str,
    support_idx: np.ndarray,
    max_source: int = 2000,
    seed: int = 0,
) -> float:
    source_mask = df[source_task].notna()
    if "split" in df.columns:
        source_mask &= df["split"] == "train"
    source_idx = df.index[source_mask].to_numpy(dtype=int)
    if len(source_idx) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    if len(source_idx) > max_source:
        source_idx = rng.choice(source_idx, size=max_source, replace=False)
    sims = tanimoto_binary_matrix(x[support_idx], x[source_idx])
    return float(sims.max(axis=1).mean())


def source_size_score(df: pd.DataFrame, source_task: str) -> float:
    source_mask = df[source_task].notna()
    if "split" in df.columns:
        source_mask &= df["split"] == "train"
    n = int(source_mask.sum())
    return float(np.log1p(n))


def random_subset(source_tasks: list[str], k: int, seed: int) -> list[str]:
    if k >= len(source_tasks):
        return list(source_tasks)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(source_tasks, size=k, replace=False).tolist())


def select_tasks_agent(
    df: pd.DataFrame,
    x: np.ndarray,
    target_task: str,
    source_tasks: list[str],
    support_idx: np.ndarray,
    k: int = 3,
    weights: dict[str, float] | None = None,
    min_overlap_for_corr: int = 5,
    max_source_for_chem: int = 2000,
    seed: int = 0,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    weights = weights or {"corr": 0.5, "chem": 0.3, "size": 0.2}
    size_values = {task: source_size_score(df, task) for task in source_tasks}
    min_size = min(size_values.values()) if size_values else 0.0
    max_size = max(size_values.values()) if size_values else 1.0

    ranking: list[dict[str, float | str]] = []
    for source_task in source_tasks:
        corr = label_correlation_score(
            df,
            source_task,
            target_task,
            support_idx,
            min_overlap=min_overlap_for_corr,
        )
        chem = chemical_overlap_score(
            x,
            df,
            source_task,
            support_idx,
            max_source=max_source_for_chem,
            seed=seed,
        )
        size = (size_values[source_task] - min_size) / max(max_size - min_size, 1e-8)
        score = weights["corr"] * corr + weights["chem"] * chem + weights["size"] * size
        ranking.append(
            {
                "source_task": source_task,
                "score": float(score),
                "corr": float(corr),
                "chem": float(chem),
                "size": float(size),
            }
        )
    ranking = sorted(ranking, key=lambda row: float(row["score"]), reverse=True)
    return ranking[: min(k, len(ranking))], ranking
