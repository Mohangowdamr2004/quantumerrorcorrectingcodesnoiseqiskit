"""Validation schemes and dataset integrity guards for ML error mitigation.

Why this module exists:
Random K-fold CV leaks depth information because shallow and deep circuits
from the same range appear in both train and validation folds. To select models
that generalize to *deeper* unseen circuits (depth 10..20), model selection MUST
use a depth-holdout split (train on depths 2..6, validate on depths 7..8).
Random K-fold CV is computed strictly as a secondary diagnostic metric.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, PredefinedSplit

from src.features import build_features
from src.models import MitigationModel, build_pipeline, build_target


def validate_dataset_frame(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Assert required columns, zero NaNs, and physical bounds [-1, 1].

    Why: Running these checks before training or evaluation catches corrupted
    CSVs before they produce misleading model weights or test metrics.
    """
    required_cols = {"id", "depth", "n_cx", "noisy_target", "ideal_target"}
    for obs in cfg["observables"]:
        required_cols.add(f"noisy_{obs}")
        required_cols.add(f"ideal_{obs}")

    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    if df.isna().any().any():
        nan_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Dataset contains NaN values in columns: {nan_cols}")

    tol = float(cfg["runtime"]["range_tolerance"])
    clip_low, clip_high = [float(v) for v in cfg["ml"]["clip"]]
    expval_cols = [
        col for col in df.columns if col.startswith("noisy_") or col.startswith("ideal_")
    ]
    min_val = float(df[expval_cols].min().min())
    max_val = float(df[expval_cols].max().max())
    if min_val < clip_low - tol or max_val > clip_high + tol:
        raise ValueError(
            f"Expectation values out of bounds [{clip_low}, {clip_high}] "
            f"(tol={tol}): min={min_val}, max={max_val}."
        )


def assert_train_below_test_depth(
    train_max_depth: int,
    test_depths: Iterable[int],
) -> None:
    """Ensure every test depth is strictly greater than the maximum train depth.

    Why: Evaluating on overlapping depths would overestimate generalization to
    deeper circuits.
    """
    test_depth_set = {int(d) for d in test_depths}
    if not test_depth_set:
        raise ValueError("test_depths cannot be empty.")
    min_test = min(test_depth_set)
    if int(train_max_depth) >= min_test:
        raise ValueError(
            f"Depth overlap/order violation: train max depth ({train_max_depth}) "
            f"must be strictly less than test min depth ({min_test})."
        )


def make_depth_holdout_split(
    df: pd.DataFrame,
    holdout_top_depths: int,
) -> tuple[PredefinedSplit, np.ndarray, np.ndarray]:
    """Build an sklearn PredefinedSplit holding out the deepest training depths.

    Why: If training depths are 2..8 and ``holdout_top_depths=2``, rows with
    depth 2..6 receive ``test_fold = -1`` (fit) and rows with depth 7..8
    receive ``test_fold = 0`` (validation). This directly mimics predicting
    deeper unseen circuits during hyperparameter search.
    """
    unique_depths = sorted(int(d) for d in df["depth"].unique())
    if holdout_top_depths <= 0 or holdout_top_depths >= len(unique_depths):
        raise ValueError(
            f"holdout_top_depths={holdout_top_depths} must be in [1, {len(unique_depths) - 1}] "
            f"for unique depths {unique_depths}."
        )

    val_depths = set(unique_depths[-holdout_top_depths:])
    test_fold = np.where(df["depth"].isin(val_depths), 0, -1)
    fit_mask = test_fold == -1
    val_mask = test_fold == 0
    return PredefinedSplit(test_fold=test_fold), fit_mask, val_mask


def compute_random_kfold_cv_mae(
    df: pd.DataFrame,
    family: str,
    feature_set: str,
    target_form: str,
    params: dict[str, Any],
    cv_folds: int,
    seed: int,
    clip: tuple[float, float],
) -> float:
    """Compute secondary shuffled K-fold CV MAE on the full training DataFrame.

    Why: Random K-fold CV measures in-distribution interpolation error across
    depths 2..8. Reporting it alongside depth-holdout MAE helps diagnose whether
    a model only memorizes shallow depths or also extrapolates upward.
    """
    X, feature_names = build_features(df, feature_set)
    y_train_target = build_target(df, target_form)
    y_ideal = df["ideal_target"].to_numpy(dtype=float)

    splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    fold_maes: list[float] = []

    for train_idx, val_idx in splitter.split(X):
        pipe = build_pipeline(family=family, seed=seed, params=params, rf_n_jobs=1)
        pipe.fit(X.iloc[train_idx], y_train_target[train_idx])
        bundle = MitigationModel(
            pipeline=pipe,
            family=family,
            feature_set=feature_set,
            target_form=target_form,
            feature_names=feature_names,
            clip=clip,
        )
        preds = bundle.predict(df.iloc[val_idx])
        fold_maes.append(float(mean_absolute_error(y_ideal[val_idx], preds)))

    return float(np.mean(fold_maes))

