"""Evaluation metrics, bootstrap confidence intervals, and sliced error tables.

Why this module exists:
Point estimates like a single test MAE do not tell us whether an ML model's
improvement over raw noisy measurements is statistically meaningful or uniform
across circuit depths and expectation-value magnitudes. Bootstrap CIs and
per-depth / per-bucket breakdowns make evaluation transparent and honest.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_raw: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, R2, signed bias, and optional % improvement over raw.

    Why:
    - MAE is the primary metric (average |predicted - ideal| error in [-1, 1]).
    - RMSE penalizes large outlier failures more heavily than MAE.
    - Bias = mean(pred - true) reveals systematic over- or under-estimation.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    bias = float(np.mean(y_pred_arr - y_true_arr))

    metrics: dict[str, float] = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias": bias,
    }
    if y_raw is not None:
        raw_mae = float(mean_absolute_error(y_true_arr, np.asarray(y_raw, dtype=float)))
        metrics["improvement_pct"] = (
            ((raw_mae - mae) / raw_mae * 100.0) if raw_mae > 0.0 else 0.0
        )
    return metrics


def bootstrap_mae_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int,
    ci: float,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Compute point MAE and percentile bootstrap confidence interval.

    Why: Resampling test circuits with replacement estimates uncertainty on the
    finite test sample without assuming Gaussian errors.
    """
    abs_errors = np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))
    n = len(abs_errors)
    point_mae = float(np.mean(abs_errors))

    boot_means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_means[i] = np.mean(abs_errors[idx])

    alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return point_mae, float(ci_low), float(ci_high)


def paired_bootstrap_mae_diff_ci(
    y_true: np.ndarray,
    y_raw: np.ndarray,
    y_model: np.ndarray,
    n_resamples: int,
    ci: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Compute paired bootstrap CI for (raw_abs_error - model_abs_error).

    Why: Comparing two methods on the *exact same* resampled circuits removes
    circuit-to-circuit difficulty variance. If the CI lies strictly above 0,
    the model beats raw noisy measurements consistently across circuits.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    raw_abs = np.abs(np.asarray(y_raw, dtype=float) - y_true_arr)
    model_abs = np.abs(np.asarray(y_model, dtype=float) - y_true_arr)
    diffs = raw_abs - model_abs
    n = len(diffs)

    boot_diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot_diffs[i] = np.mean(diffs[idx])

    alpha = (1.0 - ci) / 2.0
    ci_low, ci_high = np.quantile(boot_diffs, [alpha, 1.0 - alpha])
    excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "excludes_zero": excludes_zero,
    }


def mae_by_depth(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method_name: str,
) -> pd.DataFrame:
    """Compute per-depth MAE for one prediction method."""
    temp = pd.DataFrame(
        {
            "depth": df["depth"].to_numpy(dtype=int),
            "abs_error": np.abs(
                np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
            ),
        }
    )
    grouped = temp.groupby("depth", as_index=False)["abs_error"].mean()
    grouped = grouped.rename(columns={"abs_error": "mae"})
    grouped.insert(0, "method", method_name)
    return grouped


def mae_by_bucket(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bucket_edges: list[float],
    method_name: str,
) -> pd.DataFrame:
    """Compute MAE binned by |ideal_target| magnitude intervals.

    Why: Circuits near |ideal| = 0 have little signal to shrink, whereas
    circuits near |ideal| = 1 experience the largest absolute depolarizing decay.
    """
    abs_ideal = np.abs(np.asarray(y_true, dtype=float))
    abs_error = np.abs(np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float))
    buckets = pd.cut(abs_ideal, bins=bucket_edges, include_lowest=True)
    temp = pd.DataFrame({"bucket": buckets.astype(str), "abs_error": abs_error})
    grouped = (
        temp.groupby("bucket", as_index=False, observed=False)
        .agg(mae=("abs_error", "mean"), count=("abs_error", "size"))
    )
    grouped.insert(0, "method", method_name)
    return grouped

