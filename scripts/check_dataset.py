"""Validate generated datasets and save diagnostic Plotly HTML figures.

Why this script exists:
Before training ML models or running error-mitigation baselines, we verify that
simulated expectation values obey physical bounds [-1, 1], contain no NaNs, have
disjoint train/test depths, match config row counts, and show realistic noise
decay with depth.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import expected_row_count, load_config
from src.utils import ensure_dir, profile_paths, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for dataset validation."""
    parser = argparse.ArgumentParser(
        description="Run sanity checks and create Plotly diagnostic figures."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Noise profile name to inspect (defaults to active_noise_profile).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load train/test CSVs, run all 6 checks, and write Plotly HTML charts."""
    args = parse_args(argv)
    logger = setup_logging()

    cfg = load_config(args.config)
    profile_name = args.profile or cfg["active_noise_profile"]
    p_paths = profile_paths(cfg, profile_name)
    raw_dir = p_paths["raw"]
    figures_dir = ensure_dir(p_paths["figures"])

    train_path = raw_dir / f"{profile_name}_train.csv"
    test_path = raw_dir / f"{profile_name}_test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing dataset files for profile {profile_name!r}: "
            f"{train_path} and/or {test_path}"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    combined_df = pd.concat([train_df, test_df], ignore_index=True)

    # Check 1: No NaN values anywhere in either split.
    nan_count = int(combined_df.isna().sum().sum())
    check_no_nan = nan_count == 0

    # Check 2: Every noisy_* and ideal_* expectation value lies in [-1, 1] within tolerance.
    tol = float(cfg["runtime"]["range_tolerance"])
    expval_cols = [
        col
        for col in combined_df.columns
        if col.startswith("noisy_") or col.startswith("ideal_")
    ]
    expval_cols = [col for col in expval_cols if col != "noise_profile"]
    min_val = float(combined_df[expval_cols].min().min())
    max_val = float(combined_df[expval_cols].max().max())
    check_range = (min_val >= -1.0 - tol) and (max_val <= 1.0 + tol)

    # Check 3: Train and test depths do not overlap.
    train_depths = set(train_df["depth"].unique().tolist())
    test_depths = set(test_df["depth"].unique().tolist())
    overlap = train_depths & test_depths
    check_disjoint_depths = len(overlap) == 0

    # Check 4: Mean |noisy_target| decreases as depth increases (depolarizing decay).
    depth_stats = (
        combined_df.assign(abs_noisy=combined_df["noisy_target"].abs())
        .groupby("depth", as_index=False)["abs_noisy"]
        .mean()
        .sort_values("depth")
    )
    corr_res = spearmanr(depth_stats["depth"], depth_stats["abs_noisy"])
    spearman_rho = float(corr_res.statistic)
    shallow_mean = float(depth_stats["abs_noisy"].iloc[0])
    deep_mean = float(depth_stats["abs_noisy"].iloc[-1])
    train_abs_mean = float(train_df["noisy_target"].abs().mean())
    test_abs_mean = float(test_df["noisy_target"].abs().mean())
    check_noise_decay = (
        (spearman_rho < 0.0)
        and (deep_mean < shallow_mean)
        and (test_abs_mean < train_abs_mean)
    )

    # Check 5: Row counts match config (computed, never hardcoded).
    expected_train = expected_row_count(cfg, "train")
    expected_test = expected_row_count(cfg, "test")
    expected_total = expected_train + expected_test
    actual_train = len(train_df)
    actual_test = len(test_df)
    actual_total = len(combined_df)
    check_row_counts = (
        actual_train == expected_train
        and actual_test == expected_test
        and actual_total == expected_total
    )

    # Check 6: IDs are unique across train and test.
    check_unique_ids = combined_df["id"].is_unique

    checks = [
        (
            "1. No NaN values",
            check_no_nan,
            f"total_nans={nan_count}",
        ),
        (
            "2. Expectation values in [-1, 1]",
            check_range,
            f"min={min_val:.6f}, max={max_val:.6f}, tol={tol:.1e}",
        ),
        (
            "3. Train/test depths disjoint",
            check_disjoint_depths,
            f"overlap={sorted(overlap)}",
        ),
        (
            "4. Mean |noisy_target| decreases with depth",
            check_noise_decay,
            f"spearman_rho={spearman_rho:.3f}, shallow={shallow_mean:.4f}, "
            f"deep={deep_mean:.4f}, train_mean={train_abs_mean:.4f}, "
            f"test_mean={test_abs_mean:.4f}",
        ),
        (
            "5. Row counts match config",
            check_row_counts,
            f"train={actual_train}/{expected_train}, "
            f"test={actual_test}/{expected_test}, "
            f"total={actual_total}/{expected_total}",
        ),
        (
            "6. Unique IDs across train and test",
            check_unique_ids,
            f"unique={combined_df['id'].nunique()}/{actual_total}",
        ),
    ]

    print("\n=== Dataset Validation Checks ===")
    all_passed = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name} -> {detail}")
        if not passed:
            all_passed = False

    # Plot (a): Scatter noisy_target vs ideal_target coloured by depth (sampled).
    max_points = int(cfg["runtime"]["scatter_max_points"])
    if len(combined_df) > max_points:
        rng = np.random.default_rng(cfg["project"]["seed"])
        sample_indices = rng.choice(len(combined_df), size=max_points, replace=False)
        scatter_df = combined_df.iloc[np.sort(sample_indices)].copy()
    else:
        scatter_df = combined_df.copy()

    fig_scatter = px.scatter(
        scatter_df,
        x="ideal_target",
        y="noisy_target",
        color="depth",
        hover_data=["id", "split", "n_cx"],
        title=(
            f"Noisy vs Ideal {cfg['target_observable']} "
            f"(profile={profile_name}, n={len(scatter_df)} sampled)"
        ),
        labels={
            "ideal_target": f"Ideal <{cfg['target_observable']}>",
            "noisy_target": f"Noisy <{cfg['target_observable']}>",
            "depth": "Depth (layers)",
        },
    )
    # Add y = x reference line representing zero error.
    fig_scatter.add_shape(
        type="line",
        x0=-1.0,
        y0=-1.0,
        x1=1.0,
        y1=1.0,
        line={"dash": "dash", "color": "gray"},
    )
    scatter_path = figures_dir / f"{profile_name}_noisy_vs_ideal_scatter.html"
    fig_scatter.write_html(str(scatter_path))
    logger.info("Saved scatter plot to %s.", scatter_path)

    # Plot (b): Mean absolute error |noisy_target - ideal_target| vs depth.
    mae_df = (
        combined_df.assign(
            abs_error=(combined_df["noisy_target"] - combined_df["ideal_target"]).abs()
        )
        .groupby(["depth", "split"], as_index=False)["abs_error"]
        .mean()
        .sort_values("depth")
    )
    fig_mae = px.line(
        mae_df,
        x="depth",
        y="abs_error",
        color="split",
        markers=True,
        title=(
            f"Mean Absolute Error |noisy - ideal| vs Depth "
            f"(profile={profile_name}, target={cfg['target_observable']})"
        ),
        labels={
            "depth": "Circuit Depth (layers)",
            "abs_error": "Mean Absolute Error",
            "split": "Split",
        },
    )
    mae_path = figures_dir / f"{profile_name}_mae_vs_depth.html"
    fig_mae.write_html(str(mae_path))
    logger.info("Saved MAE-vs-depth plot to %s.", mae_path)

    if not all_passed:
        logger.error("One or more dataset checks FAILED.")
        sys.exit(1)

    logger.info("All dataset validation checks PASSED.")


if __name__ == "__main__":
    main()

