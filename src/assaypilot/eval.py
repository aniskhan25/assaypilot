from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float("nan")
    corr = spearmanr(y_true, y_pred).correlation if len(y_true) > 1 else float("nan")
    spearman = 0.0 if corr is None or np.isnan(corr) else float(corr)
    return {"rmse": rmse, "mae": mae, "r2": r2, "spearman": spearman}
