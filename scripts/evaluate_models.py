"""Evaluate selected ML models and baselines ONCE on the held-out deeper test split.

Why this script exists:
Strict separation between model selection (train_models.py) and final test
evaluation (this script) guarantees we do not overfit hyperparameters to the
deeper test circuits. Refusing to run without best_params.json enforces that
discipline programmatically.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.features import build_features
from src.metrics import (
    bootstrap_mae_ci,
    compute_regression_metrics,
    mae_by_bucket,
    mae_by_depth,
    paired_bootstrap_mae_diff_ci,
)
from src.models import MitigationModel, load_model, predict_global_rescale
from src.plotting import (
    plot_mae_by_bucket,
    plot_permutation_importance,
    plot_predicted_vs_ideal,
    plot_residual_vs_depth,
    plot_test_comparison_bar,
    plot_test_mae_vs_depth,
)
from src.utils import ensure_dir, profile_paths, setup_logging
from src.validation import assert_train_below_test_depth, validate_dataset_frame


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for final test evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate selected models on the deep-circuit test split once."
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
        help="Noise profile name (defaults to active_noise_profile).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced bootstrap resamples from ml.fast (intended for tests).",
    )
    return parser.parse_args(argv)


class _MitigationEstimatorAdapter(RegressorMixin, BaseEstimator):
    """Adapter exposing predict(X_array_or_df) for sklearn permutation_importance.

    Why: sklearn 1.9+ checks ``__sklearn_tags__`` via BaseEstimator/RegressorMixin,
    and permutation_importance shuffles numpy arrays of X. Wrapping pipeline.predict
    + residual add-back + clipping lets us measure test-set MAE increase when
    each engineered feature is shuffled.
    """

    def __init__(
        self,
        model: MitigationModel,
        noisy_target: np.ndarray,
    ) -> None:
        self.model = model
        self.noisy_target = noisy_target

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "_MitigationEstimatorAdapter":
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X, columns=self.model.feature_names)
        else:
            X_df = X
        raw_pred = np.asarray(self.model.pipeline.predict(X_df), dtype=float)
        if self.model.target_form == "residual":
            pred = self.noisy_target + raw_pred
        else:
            pred = raw_pred
        return np.clip(pred, float(self.model.clip[0]), float(self.model.clip[1]))


def _generate_findings(
    results_df: pd.DataFrame,
    depth_summary_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    val_scores_df: pd.DataFrame | None,
    winner_label: str,
    winner_family: str,
) -> list[str]:
    """Generate honest, data-backed findings strictly from observed evaluation numbers."""
    findings: list[str] = []

    raw_row = results_df[results_df["method"] == "raw_noisy"].iloc[0]
    rescale_row = results_df[results_df["method"] == "global_rescale"].iloc[0]
    win_row = results_df[results_df["method"] == winner_label].iloc[0]

    findings.append(
        f"Overall winner '{winner_label}' achieved test MAE={win_row['mae']:.5f} "
        f"(95% CI [{win_row['ci_low']:.5f}, {win_row['ci_high']:.5f}]), an "
        f"{win_row['improvement_pct']:.2f}% MAE reduction over raw_noisy "
        f"(MAE={raw_row['mae']:.5f}) vs global_rescale ({rescale_row['improvement_pct']:.2f}%, "
        f"MAE={rescale_row['mae']:.5f})."
    )

    win_pair = paired_df[paired_df["method"] == winner_label].iloc[0]
    findings.append(
        f"Paired bootstrap MAE difference (raw - {winner_label}) = "
        f"{win_pair['paired_diff_mean']:.5f} (95% CI [{win_pair['paired_ci_low']:.5f}, "
        f"{win_pair['paired_ci_high']:.5f}]); CI excludes 0: {bool(win_pair['excludes_zero'])}."
    )

    # Check depth degradation: find the first test depth where each ML family exceeds raw_noisy.
    raw_by_depth = (
        depth_summary_df[depth_summary_df["method"] == "raw_noisy"]
        .set_index("depth")["mae_mean"]
    )
    ml_methods = [
        m for m in results_df["method"].tolist() if m not in ("raw_noisy", "global_rescale")
    ]
    degraded_notes: list[str] = []
    for method in ml_methods:
        sub = depth_summary_df[depth_summary_df["method"] == method].sort_values("depth")
        worse_depths = [
            int(row["depth"])
            for _, row in sub.iterrows()
            if float(row["mae_mean"]) > float(raw_by_depth.loc[row["depth"]])
        ]
        if worse_depths:
            degraded_notes.append(
                f"{method} degrades worse than raw_noisy starting at depth {worse_depths[0]} "
                f"(depths {worse_depths})"
            )
        else:
            degraded_notes.append(
                f"{method} stays better than raw_noisy at all test depths "
                f"({int(sub['depth'].min())}..{int(sub['depth'].max())})"
            )
    findings.append("Depth extrapolation behavior: " + "; ".join(degraded_notes) + ".")

    if val_scores_df is not None and not val_scores_df.empty:
        # Check whether depth features (F2/F3) helped or hurt on depth-holdout validation.
        fs_means = val_scores_df.groupby("feature_set")["val_mae"].mean().to_dict()
        best_fs = min(fs_means, key=fs_means.get)
        findings.append(
            "Validation feature-set mean MAE: "
            + ", ".join(f"{k}={v:.5f}" for k, v in sorted(fs_means.items()))
            + f" (lowest mean val_mae: {best_fs})."
        )
        # Check whether residual beat direct on validation MAE (on average and for winner family).
        tf_means = val_scores_df.groupby("target_form")["val_mae"].mean().to_dict()
        fam_tf = (
            val_scores_df[val_scores_df["family"] == winner_family]
            .groupby("target_form")["val_mae"]
            .min()
            .to_dict()
        )
        findings.append(
            "Target form comparison (val_mae): overall means "
            + ", ".join(f"{k}={v:.5f}" for k, v in sorted(tf_means.items()))
            + f"; within {winner_family} best per target: "
            + ", ".join(f"{k}={v:.5f}" for k, v in sorted(fam_tf.items()))
            + "."
        )

    return findings


def main(argv: list[str] | None = None) -> None:
    """Run one-time test evaluation, bootstrap CIs, sliced tables, and Plotly figures."""
    args = parse_args(argv)
    logger = setup_logging()

    cfg = load_config(args.config)
    ml_cfg = cfg["ml"]
    profile_name = args.profile or cfg["active_noise_profile"]
    p_paths = profile_paths(cfg, profile_name)
    tables_dir = p_paths["tables"]
    best_params_path = tables_dir / "best_params.json"

    # Refuse to run if selection artifact does not exist.
    if not best_params_path.exists():
        logger.error(
            "Refusing to evaluate: %s does not exist. Run scripts/train_models.py first.",
            best_params_path,
        )
        sys.exit(1)

    with best_params_path.open("r", encoding="utf-8") as handle:
        best_params = json.load(handle)

    print(f"Loaded selection decisions from {best_params_path}")
    print(f"Selection timestamp (pre-test): {best_params['timestamp']}")

    if best_params["profile"] != profile_name:
        raise ValueError(
            f"best_params.json was created for profile {best_params['profile']!r}, "
            f"but requested {profile_name!r}."
        )

    # Load test CSV ONCE and validate integrity + strict depth separation.
    test_csv_path = p_paths["raw"] / f"{profile_name}_test.csv"
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_csv_path}")

    test_df = pd.read_csv(test_csv_path)
    validate_dataset_frame(test_df, cfg)

    train_depth_min, train_depth_max = best_params["train_depth_range"]
    assert_train_below_test_depth(train_depth_max, test_df["depth"].unique())
    logger.info(
        "Validated %d test rows (depths %d..%d > train max depth %d).",
        len(test_df),
        int(test_df["depth"].min()),
        int(test_df["depth"].max()),
        train_depth_max,
    )

    clip = (float(ml_cfg["clip"][0]), float(ml_cfg["clip"][1]))
    seed = int(cfg["project"]["seed"])
    n_resamples = int(
        ml_cfg["fast"]["bootstrap_resamples"]
        if args.fast
        else ml_cfg["bootstrap"]["n_resamples"]
    )
    ci_level = float(ml_cfg["bootstrap"]["ci"])
    boot_rng = np.random.default_rng(seed)

    y_true = test_df["ideal_target"].to_numpy(dtype=float)
    y_raw = test_df["noisy_target"].to_numpy(dtype=float)
    k_train = float(best_params["global_rescale_k_all_train"])
    y_rescale = predict_global_rescale(test_df, k=k_train, clip=clip)

    # Collect predictions and metrics for baselines + each model family.
    results_rows: list[dict[str, Any]] = []
    bootstrap_rows: list[dict[str, Any]] = []
    depth_summary_rows: list[pd.DataFrame] = []
    bucket_rows: list[pd.DataFrame] = []
    bucket_edges = [float(b) for b in ml_cfg["error_buckets"]]

    def _record_deterministic_method(method_name: str, preds: np.ndarray) -> None:
        m = compute_regression_metrics(y_true, preds, y_raw=y_raw)
        _, ci_lo, ci_hi = bootstrap_mae_ci(
            y_true, preds, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
        )
        paired = paired_bootstrap_mae_diff_ci(
            y_true, y_raw, preds, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
        )
        results_rows.append(
            {
                "method": method_name,
                "mae": m["mae"],
                "mae_std": 0.0,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "improvement_pct": m["improvement_pct"],
                "rmse": m["rmse"],
                "rmse_std": 0.0,
                "r2": m["r2"],
                "r2_std": 0.0,
                "bias": m["bias"],
                "bias_std": 0.0,
            }
        )
        bootstrap_rows.append(
            {
                "method": method_name,
                "mae": m["mae"],
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "paired_diff_mean": paired["mean_diff"],
                "paired_ci_low": paired["ci_low"],
                "paired_ci_high": paired["ci_high"],
                "excludes_zero": paired["excludes_zero"],
            }
        )
        d_df = mae_by_depth(test_df, y_true, preds, method_name)
        d_df = d_df.rename(columns={"mae": "mae_mean"})
        d_df["mae_std"] = 0.0
        depth_summary_rows.append(d_df)
        bucket_rows.append(mae_by_bucket(y_true, preds, bucket_edges, method_name))

    _record_deterministic_method("raw_noisy", y_raw)
    _record_deterministic_method("global_rescale", y_rescale)

    winner_family = best_params["overall_winner"]["family"]
    winner_label = f"ML:{best_params['overall_winner']['combo']}"
    winner_first_seed_preds: np.ndarray | None = None
    winner_mean_preds: np.ndarray | None = None
    winner_first_model: MitigationModel | None = None

    for family, fam_info in best_params["best_per_family"].items():
        method_name = f"ML:{fam_info['combo']}"
        seed_preds_list: list[np.ndarray] = []
        seed_metrics_list: list[dict[str, float]] = []
        seed_depth_dfs: list[pd.DataFrame] = []

        for idx, model_path in enumerate(fam_info["model_paths"]):
            model = load_model(
                model_path,
                expected_profile=profile_name,
                expected_target_observable=cfg["target_observable"],
            )
            preds = model.predict(test_df)
            seed_preds_list.append(preds)
            seed_metrics_list.append(compute_regression_metrics(y_true, preds, y_raw=y_raw))
            d_df = mae_by_depth(test_df, y_true, preds, method_name)
            d_df["seed_idx"] = idx
            seed_depth_dfs.append(d_df)

            if family == winner_family and idx == 0:
                winner_first_seed_preds = preds
                winner_first_model = model

        # Aggregate metrics across seeds (mean +- std) and use mean prediction for CIs/buckets.
        mean_preds = np.mean(seed_preds_list, axis=0)
        if family == winner_family:
            winner_mean_preds = mean_preds

        mae_vals = [m["mae"] for m in seed_metrics_list]
        rmse_vals = [m["rmse"] for m in seed_metrics_list]
        r2_vals = [m["r2"] for m in seed_metrics_list]
        bias_vals = [m["bias"] for m in seed_metrics_list]
        imp_vals = [m["improvement_pct"] for m in seed_metrics_list]

        _, ci_lo, ci_hi = bootstrap_mae_ci(
            y_true, mean_preds, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
        )
        paired = paired_bootstrap_mae_diff_ci(
            y_true, y_raw, mean_preds, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
        )

        results_rows.append(
            {
                "method": method_name,
                "mae": float(np.mean(mae_vals)),
                "mae_std": float(np.std(mae_vals)),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "improvement_pct": float(np.mean(imp_vals)),
                "rmse": float(np.mean(rmse_vals)),
                "rmse_std": float(np.std(rmse_vals)),
                "r2": float(np.mean(r2_vals)),
                "r2_std": float(np.std(r2_vals)),
                "bias": float(np.mean(bias_vals)),
                "bias_std": float(np.std(bias_vals)),
            }
        )
        bootstrap_rows.append(
            {
                "method": method_name,
                "mae": float(np.mean(mae_vals)),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "paired_diff_mean": paired["mean_diff"],
                "paired_ci_low": paired["ci_low"],
                "paired_ci_high": paired["ci_high"],
                "excludes_zero": paired["excludes_zero"],
            }
        )

        combined_depth = pd.concat(seed_depth_dfs, ignore_index=True)
        d_agg = (
            combined_depth.groupby(["method", "depth"], as_index=False)["mae"]
            .agg(mae_mean="mean", mae_std="std")
            .fillna({"mae_std": 0.0})
        )
        depth_summary_rows.append(d_agg)
        bucket_rows.append(mae_by_bucket(y_true, mean_preds, bucket_edges, method_name))

    # Reload check: load models/best_model.pkl from disk and assert predictions match in-memory.
    best_model_path = Path(best_params["overall_winner"]["best_model_path"])
    reloaded_best = load_model(
        best_model_path,
        expected_profile=profile_name,
        expected_target_observable=cfg["target_observable"],
    )
    reloaded_preds = reloaded_best.predict(test_df)
    assert winner_first_seed_preds is not None and winner_first_model is not None
    if not np.allclose(reloaded_preds, winner_first_seed_preds, atol=1e-12):
        raise AssertionError("Reloaded best_model.pkl predictions differ from in-memory predictions!")
    logger.info("Reload test PASSED: %s predictions match in-memory output (np.allclose).", best_model_path)

    # Save result CSV tables.
    ensure_dir(tables_dir)
    results_df = pd.DataFrame(results_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    depth_summary_df = pd.concat(depth_summary_rows, ignore_index=True)
    bucket_df = pd.concat(bucket_rows, ignore_index=True)

    results_df.to_csv(tables_dir / "test_results.csv", index=False)
    depth_summary_df.to_csv(tables_dir / "test_by_depth.csv", index=False)
    bucket_df.to_csv(tables_dir / "test_by_bucket.csv", index=False)
    bootstrap_df.to_csv(tables_dir / "bootstrap_ci.csv", index=False)

    # Permutation feature importance for the winner on the test set.
    X_test_win, _ = build_features(test_df, reloaded_best.feature_set)
    X_test_win = X_test_win[reloaded_best.feature_names]
    adapter = _MitigationEstimatorAdapter(reloaded_best, noisy_target=y_raw)
    perm_res = permutation_importance(
        adapter,
        X_test_win,
        y_true,
        scoring="neg_mean_absolute_error",
        n_repeats=10 if not args.fast else 3,
        random_state=seed,
        n_jobs=1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": reloaded_best.feature_names,
            "importance_mean": perm_res.importances_mean,
            "importance_std": perm_res.importances_std,
        }
    )

    # Generate all 6 test evaluation Plotly figures.
    figures_dir = ensure_dir(p_paths["figures"])
    winner_plot_preds = winner_mean_preds if winner_mean_preds is not None else reloaded_preds
    max_scatter = int(cfg["runtime"]["scatter_max_points"])

    plot_predicted_vs_ideal(
        test_df=test_df,
        raw_pred=y_raw,
        winner_pred=winner_plot_preds,
        winner_label=winner_label,
        max_points=max_scatter,
        seed=seed,
        output_path=figures_dir / f"{profile_name}_test_predicted_vs_ideal.html",
    )
    plot_test_mae_vs_depth(
        depth_summary_df=depth_summary_df,
        output_path=figures_dir / f"{profile_name}_test_mae_vs_depth.html",
    )
    plot_test_comparison_bar(
        results_df=results_df,
        output_path=figures_dir / f"{profile_name}_test_comparison_bar.html",
    )
    plot_residual_vs_depth(
        test_df=test_df,
        winner_pred=winner_plot_preds,
        winner_label=winner_label,
        output_path=figures_dir / f"{profile_name}_test_residual_vs_depth.html",
    )
    plot_permutation_importance(
        imp_df=imp_df,
        winner_label=winner_label,
        output_path=figures_dir / f"{profile_name}_test_permutation_importance.html",
    )
    plot_mae_by_bucket(
        bucket_df=bucket_df,
        output_path=figures_dir / f"{profile_name}_test_mae_by_bucket.html",
    )

    # Print formatted final table.
    print("\n=== Final Test Evaluation Table ===")
    header = (
        f"{'method':<34} | {'MAE':<15} | {'95% CI':<19} | "
        f"{'impr %':>7} | {'RMSE':>7} | {'R2':>7} | {'bias':>8}"
    )
    print(header)
    print("-" * len(header))
    for _, r in results_df.iterrows():
        mae_str = (
            f"{r['mae']:.5f}+-{r['mae_std']:.4f}"
            if r["mae_std"] > 0.0
            else f"{r['mae']:.5f}"
        )
        ci_str = f"[{r['ci_low']:.5f}, {r['ci_high']:.5f}]"
        print(
            f"{r['method']:<34} | {mae_str:<15} | {ci_str:<19} | "
            f"{r['improvement_pct']:>6.2f}% | {r['rmse']:>7.5f} | "
            f"{r['r2']:>7.4f} | {r['bias']:>+8.5f}"
        )

    # Load validation scores if present to enrich findings.
    val_scores_path = tables_dir / "validation_scores.csv"
    val_scores_df = pd.read_csv(val_scores_path) if val_scores_path.exists() else None
    findings = _generate_findings(
        results_df=results_df,
        depth_summary_df=depth_summary_df,
        paired_df=bootstrap_df,
        val_scores_df=val_scores_df,
        winner_label=winner_label,
        winner_family=winner_family,
    )
    print("\n=== Honest Findings ===")
    for item in findings:
        print(f"- {item}")


if __name__ == "__main__":
    main()

