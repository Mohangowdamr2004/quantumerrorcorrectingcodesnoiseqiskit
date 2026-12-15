"""Fair head-to-head comparison of raw noisy, rescale, ZNE, CDR, and ML winner.

Why this script exists:
Evaluates every error-mitigation method on the *exact same* test circuit subset,
joining ideal_target only here at the final comparison stage. Reports accuracy
metrics, paired bootstrap confidence intervals vs. both raw and ML, quantum
execution costs, failure counts, and Plotly visual comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_utils import (
    plot_cost_comparison,
    plot_error_histograms,
    plot_multi_method_scatter,
)
from src.config_loader import load_config
from src.metrics import (
    bootstrap_mae_ci,
    compute_regression_metrics,
    mae_by_depth,
    paired_bootstrap_mae_diff_ci,
)
from src.models import (
    fit_depth_rescale_alpha,
    fit_global_rescale_k,
    load_model,
    predict_depth_rescale,
    predict_global_rescale,
)
from src.plotting import plot_test_comparison_bar, plot_test_mae_vs_depth
from src.utils import ensure_dir, profile_paths, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for final multi-method comparison."""
    parser = argparse.ArgumentParser(
        description="Compare raw, global rescale, ZNE, CDR, and ML on the same test subset."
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
        help="Use reduced bootstrap resamples from ml.fast (for tests).",
    )
    parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Skip evaluating the ML winner model.",
    )
    return parser.parse_args(argv)


def _resolve_global_rescale_k(
    cfg: dict[str, Any],
    profile_name: str,
    tables_dir: Path,
) -> float:
    """Read global_rescale k from Prompt-2 metadata or fit it on train CSV only."""
    best_params_path = tables_dir / "best_params.json"
    if best_params_path.exists():
        with best_params_path.open("r", encoding="utf-8") as handle:
            bp = json.load(handle)
        if "global_rescale_k_all_train" in bp and bp.get("profile") == profile_name:
            return float(bp["global_rescale_k_all_train"])

    train_csv = Path(cfg["paths"]["raw"]) / f"{profile_name}_train.csv"
    train_df = pd.read_csv(train_csv)
    return fit_global_rescale_k(train_df)


def main(argv: list[str] | None = None) -> None:
    """Join baseline predictions with ideal_target and generate comparison outputs."""
    args = parse_args(argv)
    logger = setup_logging()

    cfg = load_config(args.config)
    profile_name = args.profile or cfg["active_noise_profile"]
    p_paths = profile_paths(cfg, profile_name)
    processed_dir = p_paths["processed"]
    tables_dir = ensure_dir(p_paths["tables"])
    figures_dir = ensure_dir(p_paths["figures"])

    baselines_csv = processed_dir / f"baselines_{profile_name}_test.csv"
    subset_csv = processed_dir / f"baseline_subset_{profile_name}_test.csv"
    test_csv = p_paths["raw"] / f"{profile_name}_test.csv"
    train_csv = p_paths["raw"] / f"{profile_name}_train.csv"
    baseline_params_path = tables_dir / "baseline_params.json"

    for req_path in (baselines_csv, subset_csv, test_csv, baseline_params_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Required input file missing: {req_path}")

    with baseline_params_path.open("r", encoding="utf-8") as handle:
        baseline_params = json.load(handle)

    subset_df = pd.read_csv(subset_csv)
    base_df = pd.read_csv(baselines_csv)
    test_full_df = pd.read_csv(test_csv)

    # Join strictly on the exact subset IDs so every method sees identical circuits.
    merged = subset_df[["id"]].merge(base_df, on="id", how="inner")
    merged = merged.merge(test_full_df, on="id", how="inner", suffixes=("", "_test"))
    if len(merged) != len(subset_df):
        raise ValueError(
            f"Subset alignment mismatch: subset has {len(subset_df)} IDs, "
            f"merged has {len(merged)} rows."
        )

    y_true = merged["ideal_target"].to_numpy(dtype=float)
    y_raw = merged["noisy_target"].to_numpy(dtype=float)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    k_rescale = _resolve_global_rescale_k(cfg, profile_name, tables_dir)
    y_rescale = predict_global_rescale(merged, k=k_rescale, clip=clip)
    train_df_for_fit = pd.read_csv(train_csv)
    alpha_depth = fit_depth_rescale_alpha(train_df_for_fit, clip=clip)
    y_depth_rescale = predict_depth_rescale(merged, alpha=alpha_depth, clip=clip)

    methods_preds: dict[str, np.ndarray] = {
        "raw_noisy": y_raw,
        "global_rescale": y_rescale,
    }
    failure_records: list[dict[str, Any]] = [
        {"method": "raw_noisy", "n_total": len(merged), "n_failures": 0, "sample_reasons": ""},
        {"method": "global_rescale", "n_total": len(merged), "n_failures": 0, "sample_reasons": ""},
        {"method": "depth_rescale", "n_total": len(merged), "n_failures": 0, "sample_reasons": ""},
    ]

    if baseline_params.get("chosen_zne") is not None:
        zne_preds = merged["zne_pred"].to_numpy(dtype=float)
        methods_preds["ZNE"] = zne_preds
        zne_errs = merged.loc[merged["zne_pred"].isna(), "zne_error"].dropna().unique().tolist()
        failure_records.append(
            {
                "method": "ZNE",
                "n_total": len(merged),
                "n_failures": int(np.isnan(zne_preds).sum()),
                "sample_reasons": " | ".join(str(e) for e in zne_errs[:3]),
            }
        )

    if baseline_params.get("chosen_cdr") is not None:
        cdr_preds = merged["cdr_pred"].to_numpy(dtype=float)
        methods_preds["CDR"] = cdr_preds
        cdr_errs = merged.loc[merged["cdr_pred"].isna(), "cdr_error"].dropna().unique().tolist()
        failure_records.append(
            {
                "method": "CDR",
                "n_total": len(merged),
                "n_failures": int(np.isnan(cdr_preds).sum()),
                "sample_reasons": " | ".join(str(e) for e in cdr_errs[:3]),
            }
        )

    ml_model_path = p_paths["models"] / "best_model.pkl"
    ml_preds: np.ndarray | None = None
    if args.no_ml:
        logger.warning("--no-ml flag passed; skipping ML evaluation column.")
    elif not ml_model_path.exists():
        logger.warning(
            "Warning: %s not found; skipping ML column in comparison.", ml_model_path
        )
    else:
        ml_model = load_model(
            ml_model_path,
            expected_profile=profile_name,
            expected_target_observable=cfg["target_observable"],
        )
        ml_preds = ml_model.predict(merged)
        methods_preds["ML"] = ml_preds
        failure_records.append(
            {"method": "ML", "n_total": len(merged), "n_failures": 0, "sample_reasons": ""}
        )

    n_train_circuits = int(len(train_df_for_fit))
    # Append depth_rescale after ML so existing boot_rng order for prior methods stays identical.
    methods_preds["depth_rescale"] = y_depth_rescale
    cost_map: dict[str, dict[str, Any]] = {
        "raw_noisy": {
            "noisy_executions_per_value": 1.0,
            "classical_ideal_sims_per_value": 0.0,
            "one_time_train_circuits": 0,
            "notes": "Direct noisy measurement of target observable",
        },
        "global_rescale": {
            "noisy_executions_per_value": 1.0,
            "classical_ideal_sims_per_value": 0.0,
            "one_time_train_circuits": n_train_circuits,
            "notes": "Uses same single noisy run; scalar k fitted once on train",
        },
        "depth_rescale": {
            "noisy_executions_per_value": 1.0,
            "classical_ideal_sims_per_value": 0.0,
            "one_time_train_circuits": n_train_circuits,
            "notes": f"Uses same single noisy run; depth decay alpha={alpha_depth:.5f} fitted on train",
        },
        "ZNE": {
            "noisy_executions_per_value": float(merged["zne_n_exec"].mean()),
            "classical_ideal_sims_per_value": 0.0,
            "one_time_train_circuits": 0,
            "notes": f"Noise-amplified circuit runs per value ({baseline_params['chosen_zne']['config_label']})"
            if baseline_params.get("chosen_zne")
            else "ZNE",
        },
        "CDR": {
            "noisy_executions_per_value": float(merged["cdr_n_exec"].mean()),
            "classical_ideal_sims_per_value": float(
                baseline_params["chosen_cdr"]["num_training_circuits"]
            )
            if baseline_params.get("chosen_cdr")
            else 0.0,
            "one_time_train_circuits": 0,
            "notes": "Noisy runs = num_training_circuits + 1; ideal sims are classical (0 hardware runs)",
        },
        "ML": {
            "noisy_executions_per_value": 1.0,
            "classical_ideal_sims_per_value": 0.0,
            "one_time_train_circuits": n_train_circuits,
            "notes": (
                "Assumes all observables are Z-type so one Z-basis measurement setting "
                "yields all features simultaneously"
            ),
        },
    }

    seed = int(cfg["project"]["seed"])
    n_resamples = int(
        cfg["ml"]["fast"]["bootstrap_resamples"]
        if args.fast
        else cfg["ml"]["bootstrap"]["n_resamples"]
    )
    ci_level = float(cfg["ml"]["bootstrap"]["ci"])
    boot_rng = np.random.default_rng(seed)

    comparison_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    depth_frames: list[pd.DataFrame] = []
    cost_rows: list[dict[str, Any]] = []
    error_frames: list[pd.DataFrame] = []
    scatter_frames: list[pd.DataFrame] = []

    max_scatter = int(cfg["runtime"]["scatter_max_points"])
    if len(merged) > max_scatter:
        s_rng = np.random.default_rng(seed)
        scatter_idx = np.sort(s_rng.choice(len(merged), size=max_scatter, replace=False))
    else:
        scatter_idx = np.arange(len(merged))

    for method_name, preds in methods_preds.items():
        valid_mask = np.isfinite(preds)
        y_t = y_true[valid_mask]
        y_p = preds[valid_mask]
        y_r = y_raw[valid_mask]

        metrics = compute_regression_metrics(y_t, y_p, y_raw=y_r)
        _, ci_lo, ci_hi = bootstrap_mae_ci(
            y_t, y_p, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
        )
        paired_raw = paired_bootstrap_mae_diff_ci(
            y_t, y_r, y_p, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
        )

        if ml_preds is not None:
            y_m = ml_preds[valid_mask]
            paired_ml = paired_bootstrap_mae_diff_ci(
                y_t, y_m, y_p, n_resamples=n_resamples, ci=ci_level, rng=boot_rng
            )
            ml_diff_mean = paired_ml["mean_diff"]
            ml_ci_lo = paired_ml["ci_low"]
            ml_ci_hi = paired_ml["ci_high"]
            excl_zero_ml = paired_ml["excludes_zero"]
        else:
            ml_diff_mean = float("nan")
            ml_ci_lo = float("nan")
            ml_ci_hi = float("nan")
            excl_zero_ml = False

        cost_info = cost_map[method_name]
        comparison_rows.append(
            {
                "method": method_name,
                "n_valid": int(valid_mask.sum()),
                "n_failures": int((~valid_mask).sum()),
                "mae": metrics["mae"],
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "improvement_pct": metrics["improvement_pct"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "bias": metrics["bias"],
                "noisy_runs_per_value": cost_info["noisy_executions_per_value"],
            }
        )
        ci_rows.append(
            {
                "method": method_name,
                "mae": metrics["mae"],
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "paired_vs_raw_diff_mean": paired_raw["mean_diff"],
                "paired_vs_raw_ci_low": paired_raw["ci_low"],
                "paired_vs_raw_ci_high": paired_raw["ci_high"],
                "excludes_zero_vs_raw": paired_raw["excludes_zero"],
                "paired_vs_ml_diff_mean": ml_diff_mean,
                "paired_vs_ml_ci_low": ml_ci_lo,
                "paired_vs_ml_ci_high": ml_ci_hi,
                "excludes_zero_vs_ml": excl_zero_ml,
            }
        )
        cost_rows.append({"method": method_name, **cost_info})

        d_df = mae_by_depth(merged.loc[valid_mask], y_t, y_p, method_name)
        d_df = d_df.rename(columns={"mae": "mae_mean"})
        d_df["mae_std"] = 0.0
        depth_frames.append(d_df)

        error_frames.append(
            pd.DataFrame({"method": method_name, "signed_error": y_p - y_t})
        )
        sub_mask_scatter = np.isfinite(preds[scatter_idx])
        scatter_frames.append(
            pd.DataFrame(
                {
                    "method": method_name,
                    "ideal_target": y_true[scatter_idx][sub_mask_scatter],
                    "prediction": preds[scatter_idx][sub_mask_scatter],
                }
            )
        )

    comp_df = pd.DataFrame(comparison_rows)
    ci_df = pd.DataFrame(ci_rows)
    depth_df = pd.concat(depth_frames, ignore_index=True)
    cost_df = pd.DataFrame(cost_rows)
    failures_df = pd.DataFrame(failure_records)
    errors_df = pd.concat(error_frames, ignore_index=True)
    scatter_df = pd.concat(scatter_frames, ignore_index=True)

    comp_df.to_csv(tables_dir / "final_comparison.csv", index=False)
    depth_df.to_csv(tables_dir / "final_by_depth.csv", index=False)
    cost_df.to_csv(tables_dir / "final_cost.csv", index=False)
    ci_df.to_csv(tables_dir / "final_ci.csv", index=False)
    failures_df.to_csv(tables_dir / "final_failures.csv", index=False)

    # Save 5 Plotly HTML figures.
    plot_test_comparison_bar(comp_df, figures_dir / f"{profile_name}_final_mae_bar.html")
    plot_test_mae_vs_depth(depth_df, figures_dir / f"{profile_name}_final_mae_vs_depth.html")
    plot_cost_comparison(cost_df, figures_dir / f"{profile_name}_final_cost_comparison.html")
    plot_error_histograms(errors_df, figures_dir / f"{profile_name}_final_error_histograms.html")
    plot_multi_method_scatter(scatter_df, figures_dir / f"{profile_name}_final_pred_vs_ideal.html")

    print("\n=== Final Comparison Table (Same Test Subset) ===")
    header = (
        f"{'method':<15} | {'MAE':<9} | {'95% CI':<19} | {'impr %':>7} | "
        f"{'RMSE':>7} | {'bias':>8} | {'noisy runs/val':>14}"
    )
    print(header)
    print("-" * len(header))
    for _, r in comp_df.iterrows():
        ci_str = f"[{r['ci_low']:.5f}, {r['ci_high']:.5f}]"
        print(
            f"{r['method']:<15} | {r['mae']:<9.5f} | {ci_str:<19} | "
            f"{r['improvement_pct']:>6.2f}% | {r['rmse']:>7.5f} | "
            f"{r['bias']:>+8.5f} | {r['noisy_runs_per_value']:>14.1f}"
        )

    print("\n=== Cost Table (Hardware vs Classical) ===")
    print(cost_df.to_string(index=False))
    print("\nNote: ML assumes all observables are Z-type, so one measurement setting yields all features.")

    print("\n=== Paired Bootstrap CI Summary ===")
    for _, cr in ci_df.iterrows():
        if cr["method"] == "raw_noisy":
            continue
        ml_msg = ""
        if ml_preds is not None and cr["method"] != "ML":
            ml_msg = (
                f" | vs ML: diff={cr['paired_vs_ml_diff_mean']:+.5f} "
                f"[{cr['paired_vs_ml_ci_low']:+.5f}, {cr['paired_vs_ml_ci_high']:+.5f}] "
                f"(excludes 0: {bool(cr['excludes_zero_vs_ml'])})"
            )
        print(
            f"{cr['method']:<15} | vs raw: diff={cr['paired_vs_raw_diff_mean']:+.5f} "
            f"[{cr['paired_vs_raw_ci_low']:+.5f}, {cr['paired_vs_raw_ci_high']:+.5f}] "
            f"(excludes 0: {bool(cr['excludes_zero_vs_raw'])}){ml_msg}"
        )

    # Honest findings generated directly from observed numbers.
    best_row = comp_df.sort_values("mae").iloc[0]
    depth_winners = (
        depth_df.sort_values(["depth", "mae_mean"])
        .groupby("depth", as_index=False)
        .first()
    )
    winner_summary = (
        depth_winners.groupby("method")["depth"]
        .apply(lambda s: list(s.astype(int)))
        .to_dict()
    )

    print("\n=== Honest Findings ===")
    print(
        f"- Overall lowest test MAE on the {len(merged)}-circuit subset: "
        f"{best_row['method']} (MAE={best_row['mae']:.5f}, "
        f"improvement={best_row['improvement_pct']:.2f}% over raw_noisy)."
    )
    print(f"- Winner per test depth: {winner_summary}.")
    if "ML" in methods_preds:
        ml_mae = float(comp_df.loc[comp_df["method"] == "ML", "mae"].iloc[0])
        for b_name in ("ZNE", "CDR"):
            if b_name in methods_preds:
                b_mae = float(comp_df.loc[comp_df["method"] == b_name, "mae"].iloc[0])
                b_ci = ci_df.loc[ci_df["method"] == b_name].iloc[0]
                relation = "beats" if ml_mae < b_mae else "trails"
                print(
                    f"- ML ({ml_mae:.5f}) {relation} {b_name} ({b_mae:.5f}); "
                    f"paired diff (ML - {b_name}) = {b_ci['paired_vs_ml_diff_mean']:+.5f} "
                    f"(excludes 0: {bool(b_ci['excludes_zero_vs_ml'])})."
                )
    print(
        "- Execution costs: "
        + ", ".join(
            f"{r['method']}={r['noisy_executions_per_value']:.1f} noisy runs/val"
            for _, r in cost_df.iterrows()
        )
        + f" (ML also had a one-time offline cost of {n_train_circuits} train circuits)."
    )
    print(
        "- Failure counts: "
        + ", ".join(
            f"{r['method']}={r['n_failures']}/{r['n_total']}"
            for _, r in failures_df.iterrows()
        )
        + "."
    )


if __name__ == "__main__":
    main()

