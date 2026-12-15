"""Run Stage 4 experiments (E1-E5) probing when ML error mitigation works or fails.

Why this script exists:
Evaluating a single test MAE hides important failure modes. These five
controlled experiments test:
  E1. Noise realism: simple depolarizing vs. realistic hardware noise.
  E2. Training size: how many shallow circuits ML needs to beat baselines.
  E3. Depth limit: at what circuit depth shallow-trained ML stops extrapolating.
  E4. Noise mismatch: how badly ML degrades if deployed on shifted noise rates.
  E5. Finite shots: how shot sampling variance limits mitigation vs. theory floor.

Protocol rule:
All model hyperparameters and model families come strictly from each profile's
pre-selected ``results/tables/<profile>/best_params.json`` (chosen on validation
data in Prompt 2). Experiments refit with those FIXED settings and NEVER tune or
select anything using test data.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.features import build_features
from src.metrics import compute_regression_metrics
from src.models import (
    MitigationModel,
    build_pipeline,
    build_target,
    fit_depth_rescale_alpha,
    fit_global_rescale_k,
    load_model,
    predict_depth_rescale,
    predict_global_rescale,
)
from src.utils import ensure_dir, profile_paths, save_json, setup_logging, utc_timestamp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stage 4 experiments."""
    parser = argparse.ArgumentParser(
        description="Run Stage 4 diagnostic experiments (E1-E5)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=["E1", "E2", "E3", "E4", "E5"],
        choices=["E1", "E2", "E3", "E4", "E5"],
        help="Subset of experiments to run (default: E1 E2 E3 E4 E5).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use reduced fractions/repeats/depths from experiments.fast (for tests).",
    )
    return parser.parse_args(argv)


def _restore_sklearn_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON-saved lists back to tuples where sklearn expects them."""
    restored: dict[str, Any] = {}
    for k, v in params.items():
        if k.endswith("hidden_layer_sizes") and isinstance(v, list):
            restored[k] = tuple(int(x) for x in v)
        else:
            restored[k] = v
    return restored


def _load_best_params(cfg: dict[str, Any], profile: str) -> dict[str, Any]:
    """Load pre-selected hyperparameters from results/tables/<profile>/best_params.json."""
    bp_path = profile_paths(cfg, profile)["tables"] / "best_params.json"
    if not bp_path.exists():
        raise FileNotFoundError(
            f"Missing {bp_path}. Run train_models.py for profile {profile!r} first."
        )
    with bp_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _fit_fixed_winner(
    train_df: pd.DataFrame,
    winner_cfg: dict[str, Any],
    seed: int,
    clip: tuple[float, float],
) -> MitigationModel:
    """Refit the pre-selected winner architecture with FIXED hyperparameters."""
    family = str(winner_cfg["family"])
    feature_set = str(winner_cfg["feature_set"])
    target_form = str(winner_cfg["target_form"])
    params = _restore_sklearn_params(winner_cfg["best_params"])

    X, feature_names = build_features(train_df, feature_set)
    y = build_target(train_df, target_form)
    pipe = build_pipeline(family=family, seed=seed, params=params, rf_n_jobs=-1)
    pipe.fit(X, y)
    return MitigationModel(
        pipeline=pipe,
        family=family,
        feature_set=feature_set,
        target_form=target_form,
        feature_names=feature_names,
        clip=clip,
    )


def _ensure_dataset_split(
    config_path: str,
    cfg: dict[str, Any],
    profile: str,
    split_name: str,
) -> Path:
    """Generate a missing raw train/test CSV via scripts/generate_dataset.py."""
    csv_path = profile_paths(cfg, profile)["raw"] / f"{profile}_{split_name}.csv"
    if csv_path.exists():
        return csv_path

    cmd = [
        sys.executable,
        "scripts/generate_dataset.py",
        "--config",
        config_path,
        "--profile",
        profile,
        "--splits",
        split_name,
    ]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed generating {split_name} dataset for profile {profile!r}."
        )
    return csv_path


def _save_fig(fig: go.Figure, path: Path) -> Path:
    ensure_dir(path.parent)
    fig.write_html(str(path))
    return path


def run_e1_noise_realism(
    cfg: dict[str, Any],
    profiles: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """E1: Compare default vs realistic across raw, depth_rescale, global_rescale, ZNE, CDR, ML."""
    rows: list[dict[str, Any]] = []
    for prof in profiles:
        comp_path = profile_paths(cfg, prof)["tables"] / "final_comparison.csv"
        if not comp_path.exists():
            raise FileNotFoundError(
                f"E1 requires {comp_path}. Run compare_methods.py for profile {prof!r} first."
            )
        comp_df = pd.read_csv(comp_path)
        comp_df.insert(0, "profile", prof)
        rows.append(comp_df)

    e1_df = pd.concat(rows, ignore_index=True)
    for prof in profiles:
        out_path = profile_paths(cfg, prof)["tables"] / "exp_E1_noise_realism.csv"
        ensure_dir(out_path.parent)
        e1_df[e1_df["profile"] == prof].to_csv(out_path, index=False)

    # Compute ML advantage over simple baselines for each profile.
    advantage: dict[str, dict[str, float]] = {}
    for prof in profiles:
        sub = e1_df[e1_df["profile"] == prof].set_index("method")
        if "ML" in sub.index:
            ml_mae = float(sub.loc["ML", "mae"])
            prof_adv: dict[str, float] = {"ml_mae": ml_mae}
            for base_m in ("raw_noisy", "global_rescale", "depth_rescale", "ZNE", "CDR"):
                if base_m in sub.index:
                    b_mae = float(sub.loc[base_m, "mae"])
                    prof_adv[f"gain_over_{base_m}_mae"] = b_mae - ml_mae
                    prof_adv[f"gain_over_{base_m}_pct"] = (
                        (b_mae - ml_mae) / b_mae * 100.0 if b_mae > 0 else 0.0
                    )
            advantage[prof] = prof_adv

    method_order = ["raw_noisy", "global_rescale", "depth_rescale", "ZNE", "CDR", "ML"]
    plot_df = e1_df.copy()
    plot_df["method"] = pd.Categorical(plot_df["method"], categories=method_order, ordered=True)
    plot_df = plot_df.sort_values(["profile", "method"])

    fig = px.bar(
        plot_df,
        x="method",
        y="mae",
        color="profile",
        barmode="group",
        error_y=plot_df["ci_high"] - plot_df["mae"],
        error_y_minus=plot_df["mae"] - plot_df["ci_low"],
        title="E1: Noise Realism Comparison (Default vs Realistic)",
        labels={"method": "Method", "mae": "Test MAE (95% Bootstrap CI)", "profile": "Profile"},
    )
    _save_fig(fig, Path(cfg["paths"]["figures"]) / "exp_E1_noise_realism.html")

    return e1_df, {"per_profile_ml_advantage": advantage}


def run_e2_training_size(
    cfg: dict[str, Any],
    profiles: list[str],
    fast: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """E2: Stratified learning curve vs training set size on the full test split."""
    exp_cfg = cfg["experiments"]
    fractions = [
        float(f)
        for f in (exp_cfg["fast"]["fractions"] if fast else exp_cfg["training_size"]["fractions"])
    ]
    repeats = int(exp_cfg["fast"]["repeats"] if fast else exp_cfg["training_size"]["repeats"])
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    project_seed = int(cfg["project"]["seed"])
    fit_seed = int(cfg["ml"]["seeds"][0])

    all_rows: list[dict[str, Any]] = []
    ref_lines: dict[str, dict[str, float]] = {}

    for prof in profiles:
        p_paths = profile_paths(cfg, prof)
        bp = _load_best_params(cfg, prof)
        winner_cfg = bp["overall_winner"]

        train_df = pd.read_csv(p_paths["raw"] / f"{prof}_train.csv")
        test_df = pd.read_csv(p_paths["raw"] / f"{prof}_test.csv")
        y_test = test_df["ideal_target"].to_numpy(dtype=float)

        # Reference baselines evaluated on the same test set (or subset for ZNE/CDR).
        raw_mae = float(mean_absolute_error(y_test, test_df["noisy_target"].to_numpy(dtype=float)))
        k_glob = fit_global_rescale_k(train_df)
        glob_mae = float(mean_absolute_error(y_test, predict_global_rescale(test_df, k_glob, clip)))
        alpha_d = fit_depth_rescale_alpha(train_df, clip)
        depth_mae = float(mean_absolute_error(y_test, predict_depth_rescale(test_df, alpha_d, clip)))
        refs: dict[str, float] = {
            "raw_noisy": raw_mae,
            "global_rescale": glob_mae,
            "depth_rescale": depth_mae,
        }
        comp_path = p_paths["tables"] / "final_comparison.csv"
        if comp_path.exists():
            comp_df = pd.read_csv(comp_path).set_index("method")
            for b_name in ("ZNE", "CDR"):
                if b_name in comp_df.index:
                    refs[b_name] = float(comp_df.loc[b_name, "mae"])
        ref_lines[prof] = refs

        # Stratified sampling by depth for each (fraction, repeat).
        depth_groups = {
            int(d): grp.index.to_numpy()
            for d, grp in train_df.groupby("depth")
        }

        prof_rows: list[dict[str, Any]] = []
        for frac in fractions:
            repeat_maes: list[float] = []
            repeat_rmses: list[float] = []
            n_samples_used = 0
            for rep in range(repeats):
                if frac >= 1.0:
                    chosen_idx = train_df.index.to_numpy()
                else:
                    rep_seed = int(
                        np.random.SeedSequence(
                            [project_seed, rep, int(round(frac * 10000))]
                        ).generate_state(1, dtype=np.uint32)[0]
                    )
                    rng = np.random.default_rng(rep_seed)
                    parts = []
                    for d in sorted(depth_groups.keys()):
                        idx_arr = depth_groups[d]
                        n_take = max(1, int(round(frac * len(idx_arr))))
                        parts.append(np.sort(rng.choice(idx_arr, size=n_take, replace=False)))
                    chosen_idx = np.concatenate(parts)

                sub_train = train_df.loc[chosen_idx].reset_index(drop=True)
                n_samples_used = len(sub_train)
                model = _fit_fixed_winner(sub_train, winner_cfg, seed=fit_seed, clip=clip)
                preds = model.predict(test_df)
                m = compute_regression_metrics(y_test, preds)
                repeat_maes.append(m["mae"])
                repeat_rmses.append(m["rmse"])

            prof_rows.append(
                {
                    "profile": prof,
                    "winner_combo": winner_cfg["combo"],
                    "fraction": frac,
                    "n_train_circuits": n_samples_used,
                    "repeats": repeats,
                    "mae_mean": float(np.mean(repeat_maes)),
                    "mae_std": float(np.std(repeat_maes)),
                    "rmse_mean": float(np.mean(repeat_rmses)),
                }
            )

        prof_df = pd.DataFrame(prof_rows)
        ensure_dir(p_paths["tables"])
        prof_df.to_csv(p_paths["tables"] / "exp_E2_training_size.csv", index=False)
        all_rows.append(prof_df)

    e2_df = pd.concat(all_rows, ignore_index=True)

    fig = make_subplots(
        rows=1,
        cols=len(profiles),
        subplot_titles=[f"Profile: {p}" for p in profiles],
    )
    for col_idx, prof in enumerate(profiles, start=1):
        sub = e2_df[e2_df["profile"] == prof].sort_values("n_train_circuits")
        x = sub["n_train_circuits"].to_numpy()
        y = sub["mae_mean"].to_numpy()
        s = sub["mae_std"].to_numpy()

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                name=f"{prof} ML",
                line={"width": 3},
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x, x[::-1]]),
                y=np.concatenate([y + s, (y - s)[::-1]]),
                fill="toself",
                fillcolor="rgba(31,119,180,0.18)",
                line={"color": "rgba(255,255,255,0)"},
                showlegend=False,
                name=f"{prof} +/- std",
            ),
            row=1,
            col=col_idx,
        )
        for ref_name, ref_val in ref_lines[prof].items():
            fig.add_hline(
                y=ref_val,
                line_dash="dash",
                annotation_text=f"{ref_name}={ref_val:.4f}",
                annotation_position="top right",
                row=1,
                col=col_idx,
            )

    fig.update_xaxes(title_text="Number of Training Circuits")
    fig.update_yaxes(title_text="Test MAE")
    fig.update_layout(title="E2: Test MAE vs Training Set Size (Fixed Winner Hyperparameters)", height=500)
    _save_fig(fig, Path(cfg["paths"]["figures"]) / "exp_E2_learning_curves.html")

    return e2_df, {"reference_lines": ref_lines}


def run_e3_depth_limit(
    cfg: dict[str, Any],
    profiles: list[str],
    fast: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E3: Train on depths 2..k and measure per-depth MAE and breaking depths."""
    exp_cfg = cfg["experiments"]
    k_options = [
        int(k)
        for k in (exp_cfg["fast"]["train_max_depth_options"] if fast else exp_cfg["depth_limit"]["train_max_depth_options"])
    ]
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    fit_seed = int(cfg["ml"]["seeds"][0])

    all_depth_rows: list[pd.DataFrame] = []
    breaking_rows: list[dict[str, Any]] = []

    for prof in profiles:
        p_paths = profile_paths(cfg, prof)
        bp = _load_best_params(cfg, prof)
        winner_cfg = bp["overall_winner"]

        train_df = pd.read_csv(p_paths["raw"] / f"{prof}_train.csv")
        test_df = pd.read_csv(p_paths["raw"] / f"{prof}_test.csv")

        raw_by_depth = (
            test_df.assign(err=(test_df["noisy_target"] - test_df["ideal_target"]).abs())
            .groupby("depth")["err"]
            .mean()
            .to_dict()
        )
        zne_by_depth: dict[int, float] = {}
        final_depth_path = p_paths["tables"] / "final_by_depth.csv"
        if final_depth_path.exists():
            fd = pd.read_csv(final_depth_path)
            zne_sub = fd[fd["method"] == "ZNE"]
            zne_by_depth = dict(zip(zne_sub["depth"].astype(int), zne_sub["mae_mean"].astype(float)))

        prof_rows: list[dict[str, Any]] = []
        for k in k_options:
            sub_train = train_df[train_df["depth"] <= k].reset_index(drop=True)
            model = _fit_fixed_winner(sub_train, winner_cfg, seed=fit_seed, clip=clip)
            preds = model.predict(test_df)
            temp = pd.DataFrame(
                {
                    "depth": test_df["depth"].to_numpy(dtype=int),
                    "abs_err": np.abs(preds - test_df["ideal_target"].to_numpy(dtype=float)),
                }
            )
            per_d = temp.groupby("depth", as_index=False)["abs_err"].mean().sort_values("depth")

            break_raw: int | str = "none"
            break_zne: int | str = "none"
            for _, r in per_d.iterrows():
                d = int(r["depth"])
                mae_d = float(r["abs_err"])
                raw_d = float(raw_by_depth[d])
                zne_d = float(zne_by_depth[d]) if d in zne_by_depth else float("nan")
                if break_raw == "none" and mae_d > raw_d:
                    break_raw = d
                if break_zne == "none" and np.isfinite(zne_d) and mae_d > zne_d:
                    break_zne = d

                prof_rows.append(
                    {
                        "profile": prof,
                        "train_max_depth": k,
                        "n_train_circuits": len(sub_train),
                        "test_depth": d,
                        "ml_mae": mae_d,
                        "raw_mae": raw_d,
                        "zne_mae": zne_d,
                    }
                )

            breaking_rows.append(
                {
                    "profile": prof,
                    "train_max_depth": k,
                    "overall_test_mae": float(temp["abs_err"].mean()),
                    "breaking_depth_vs_raw": break_raw,
                    "breaking_depth_vs_zne": break_zne,
                }
            )

        prof_df = pd.DataFrame(prof_rows)
        ensure_dir(p_paths["tables"])
        prof_df.to_csv(p_paths["tables"] / "exp_E3_depth_limit.csv", index=False)
        all_depth_rows.append(prof_df)

    e3_df = pd.concat(all_depth_rows, ignore_index=True)
    break_df = pd.DataFrame(breaking_rows)
    for prof in profiles:
        break_df[break_df["profile"] == prof].to_csv(
            profile_paths(cfg, prof)["tables"] / "exp_E3_breaking_depths.csv",
            index=False,
        )

    fig = px.line(
        e3_df,
        x="test_depth",
        y="ml_mae",
        color="train_max_depth",
        facet_col="profile",
        markers=True,
        title="E3: Extrapolation Depth Limit (Trained on 2..k, Tested on 10..20)",
        labels={
            "test_depth": "Test Circuit Depth",
            "ml_mae": "Test MAE",
            "train_max_depth": "Max Train Depth k",
        },
    )
    _save_fig(fig, Path(cfg["paths"]["figures"]) / "exp_E3_depth_limit.html")

    return e3_df, break_df


def run_e4_noise_mismatch(
    config_path: str,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """E4: Evaluate train_profile model on shifted test_profiles (allow_profile_mismatch=True)."""
    mm_cfg = cfg["experiments"]["mismatch"]
    train_prof = str(mm_cfg["train_profile"])
    test_profiles = [str(p) for p in mm_cfg["test_profiles"]]
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    fit_seed = int(cfg["ml"]["seeds"][0])

    bp_source = _load_best_params(cfg, train_prof)
    winner_cfg = bp_source["overall_winner"]
    source_model_path = profile_paths(cfg, train_prof)["models"] / "best_model.pkl"

    rows: list[dict[str, Any]] = []
    for test_prof in test_profiles:
        test_csv = _ensure_dataset_split(config_path, cfg, test_prof, "test")
        test_df = pd.read_csv(test_csv)
        y_test = test_df["ideal_target"].to_numpy(dtype=float)
        raw_mae = float(mean_absolute_error(y_test, test_df["noisy_target"].to_numpy(dtype=float)))

        # ONLY place in the project where allow_profile_mismatch=True is used.
        source_model = load_model(
            source_model_path,
            expected_profile=test_prof,
            expected_target_observable=cfg["target_observable"],
            allow_profile_mismatch=True,
        )
        mismatch_preds = source_model.predict(test_df)
        mismatch_m = compute_regression_metrics(y_test, mismatch_preds, y_raw=test_df["noisy_target"].to_numpy(dtype=float))

        # Reference column: model trained natively on the target profile.
        target_best_pkl = profile_paths(cfg, test_prof)["models"] / "best_model.pkl"
        if target_best_pkl.exists():
            ref_model = load_model(
                target_best_pkl,
                expected_profile=test_prof,
                expected_target_observable=cfg["target_observable"],
            )
            ref_source = "saved_best_model"
        else:
            target_train_csv = _ensure_dataset_split(config_path, cfg, test_prof, "train")
            target_train_df = pd.read_csv(target_train_csv)
            ref_model = _fit_fixed_winner(target_train_df, winner_cfg, seed=fit_seed, clip=clip)
            ref_source = "refit_fixed_winner"

        ref_preds = ref_model.predict(test_df)
        ref_mae = float(mean_absolute_error(y_test, ref_preds))

        rows.append(
            {
                "train_profile": train_prof,
                "test_profile": test_prof,
                "raw_mae": raw_mae,
                "mismatch_ml_mae": mismatch_m["mae"],
                "mismatch_impr_pct": mismatch_m["improvement_pct"],
                "retrained_target_mae": ref_mae,
                "mismatch_penalty_mae": mismatch_m["mae"] - ref_mae,
                "reference_source": ref_source,
            }
        )

    e4_df = pd.DataFrame(rows)
    out_path = profile_paths(cfg, train_prof)["tables"] / "exp_E4_noise_mismatch.csv"
    ensure_dir(out_path.parent)
    e4_df.to_csv(out_path, index=False)

    # Heatmap comparing mismatch ML vs retrained target ML and raw noisy.
    heat_df = e4_df.set_index("test_profile")[
        ["raw_mae", "mismatch_ml_mae", "retrained_target_mae"]
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=heat_df.values,
            x=["Raw Noisy", f"Trained on '{train_prof}'", "Retrained on Target"],
            y=list(heat_df.index),
            text=[[f"{v:.4f}" for v in r] for r in heat_df.values],
            texttemplate="%{text}",
            colorscale="Viridis_r",
            colorbar={"title": "Test MAE"},
        )
    )
    fig.update_layout(
        title=f"E4: Noise Mismatch Matrix (Source='{train_prof}' Evaluated Across Profiles)",
        xaxis_title="Evaluation Model",
        yaxis_title="Test Noise Profile",
    )
    _save_fig(fig, Path(cfg["paths"]["figures"]) / "exp_E4_noise_mismatch_heatmap.html")

    return e4_df


def run_e5_finite_shots(
    config_path: str,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """E5: Evaluate exact-trained default ML model on finite-shot test splits."""
    shot_profiles = [str(p) for p in cfg["experiments"]["shots"]["profiles"]]
    source_prof = cfg["active_noise_profile"]
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))

    bp = _load_best_params(cfg, source_prof)
    k_glob = float(bp["global_rescale_k_all_train"])
    train_df = pd.read_csv(profile_paths(cfg, source_prof)["raw"] / f"{source_prof}_train.csv")
    alpha_d = fit_depth_rescale_alpha(train_df, clip=clip)

    exact_test_df = pd.read_csv(profile_paths(cfg, source_prof)["raw"] / f"{source_prof}_test.csv")
    v_exact = exact_test_df["noisy_target"].to_numpy(dtype=float)

    model = load_model(
        profile_paths(cfg, source_prof)["models"] / "best_model.pkl",
        expected_profile=source_prof,
        expected_target_observable=cfg["target_observable"],
    )

    rows: list[dict[str, Any]] = []
    for sp in shot_profiles:
        shots = int(cfg["noise_profiles"][sp]["shots"])
        test_csv = _ensure_dataset_split(config_path, cfg, sp, "test")
        test_df = pd.read_csv(test_csv)
        y_true = test_df["ideal_target"].to_numpy(dtype=float)
        y_raw = test_df["noisy_target"].to_numpy(dtype=float)

        raw_mae = float(mean_absolute_error(y_true, y_raw))
        glob_mae = float(mean_absolute_error(y_true, predict_global_rescale(test_df, k_glob, clip)))
        depth_mae = float(mean_absolute_error(y_true, predict_depth_rescale(test_df, alpha_d, clip)))
        ml_mae = float(mean_absolute_error(y_true, model.predict(test_df)))

        # Theoretical shot-noise standard error of mean of a +-1 observable: sqrt((1 - v^2)/N).
        shot_floor = float(np.mean(np.sqrt(np.maximum(0.0, 1.0 - v_exact ** 2) / float(shots))))

        rows.append(
            {
                "profile": sp,
                "shots": shots,
                "raw_mae": raw_mae,
                "global_rescale_mae": glob_mae,
                "depth_rescale_mae": depth_mae,
                "ml_mae": ml_mae,
                "theoretical_shot_floor_rmse": shot_floor,
            }
        )

    e5_df = pd.DataFrame(rows).sort_values("shots").reset_index(drop=True)
    out_path = profile_paths(cfg, source_prof)["tables"] / "exp_E5_finite_shots.csv"
    ensure_dir(out_path.parent)
    e5_df.to_csv(out_path, index=False)

    melted = e5_df.melt(
        id_vars=["shots", "profile"],
        value_vars=[
            "raw_mae",
            "global_rescale_mae",
            "depth_rescale_mae",
            "ml_mae",
            "theoretical_shot_floor_rmse",
        ],
        var_name="metric",
        value_name="error",
    )
    fig = px.line(
        melted,
        x="shots",
        y="error",
        color="metric",
        markers=True,
        log_x=True,
        title="E5: Finite-Shot Noise Impact vs Theoretical Shot-Noise Floor",
        labels={"shots": "Measurement Shots (log scale)", "error": "Error (MAE / Shot Floor)", "metric": "Method"},
    )
    _save_fig(fig, Path(cfg["paths"]["figures"]) / "exp_E5_finite_shots.html")

    return e5_df


def _build_findings(summary: dict[str, Any]) -> list[str]:
    """Build honest findings strictly from computed experiment outputs."""
    findings: list[str] = [
        "Protocol: all experiments used FIXED hyperparameters and model families from each profile's pre-test best_params.json (never tuned on test data)."
    ]

    if "E1" in summary:
        adv = summary["E1"]["per_profile_ml_advantage"]
        if "default" in adv and "realistic" in adv:
            d_gain = adv["default"].get("gain_over_depth_rescale_pct", 0.0)
            r_gain = adv["realistic"].get("gain_over_depth_rescale_pct", 0.0)
            findings.append(
                f"E1 (Noise realism): ML vs depth_rescale relative MAE reduction is "
                f"{d_gain:.2f}% on default (ml_mae={adv['default']['ml_mae']:.5f}) and "
                f"{r_gain:.2f}% on realistic (ml_mae={adv['realistic']['ml_mae']:.5f})."
            )

    if "E2" in summary:
        for prof, rows in summary["E2"]["rows_by_profile"].items():
            refs = summary["E2"]["reference_lines"][prof]
            beating_raw = [r["fraction"] for r in rows if r["mae_mean"] < refs["raw_noisy"]]
            min_f = min(beating_raw) if beating_raw else "none"
            beating_zne = (
                [r["fraction"] for r in rows if r["mae_mean"] < refs["ZNE"]]
                if "ZNE" in refs
                else []
            )
            min_zne = min(beating_zne) if beating_zne else "none"
            findings.append(
                f"E2 ({prof} training size): smallest fraction beating raw_noisy={min_f}, "
                f"beating ZNE={min_zne} (100% MAE={rows[-1]['mae_mean']:.5f})."
            )

    if "E3" in summary:
        for r in summary["E3"]["breaking_depths"]:
            findings.append(
                f"E3 ({r['profile']} k={r['train_max_depth']}): overall test MAE={r['overall_test_mae']:.5f}, "
                f"breaking_depth_vs_raw={r['breaking_depth_vs_raw']}, "
                f"breaking_depth_vs_zne={r['breaking_depth_vs_zne']}."
            )

    if "E4" in summary:
        for r in summary["E4"]["rows"]:
            findings.append(
                f"E4 (train={r['train_profile']} -> test={r['test_profile']}): "
                f"mismatch ML MAE={r['mismatch_ml_mae']:.5f} vs raw={r['raw_mae']:.5f} "
                f"vs retrained={r['retrained_target_mae']:.5f}."
            )

    if "E5" in summary:
        for r in summary["E5"]["rows"]:
            findings.append(
                f"E5 (shots={r['shots']}): ML MAE={r['ml_mae']:.5f}, "
                f"raw={r['raw_mae']:.5f}, theoretical_shot_floor_rmse={r['theoretical_shot_floor_rmse']:.5f}."
            )

    return findings


def main(argv: list[str] | None = None) -> None:
    """Execute requested Stage 4 experiments and save tables, figures, and summary JSON."""
    args = parse_args(argv)
    logger = setup_logging()
    overall_start = time.perf_counter()

    cfg = load_config(args.config)
    profiles_sd = [str(p) for p in cfg["experiments"]["profiles_for_size_and_depth"]]
    requested = set(args.only)

    print("Protocol: Experiments refit FIXED hyperparameters/families from best_params.json and never tune on test data.")

    summary: dict[str, Any] = {
        "generated_at_utc": utc_timestamp(),
        "fast_mode": bool(args.fast),
        "protocol": "Fixed hyperparameters from best_params.json; no test-set tuning.",
    }

    if "E1" in requested:
        logger.info("Running E1: Noise realism...")
        e1_df, e1_meta = run_e1_noise_realism(cfg, profiles_sd)
        summary["E1"] = {"rows": e1_df.to_dict(orient="records"), **e1_meta}
        print("\n=== Experiment E1: Noise Realism ===")
        print(e1_df[["profile", "method", "mae", "improvement_pct", "noisy_runs_per_value"]].to_string(index=False))

    if "E2" in requested:
        logger.info("Running E2: Training size...")
        e2_df, e2_meta = run_e2_training_size(cfg, profiles_sd, fast=args.fast)
        summary["E2"] = {
            "rows_by_profile": {
                p: e2_df[e2_df["profile"] == p].to_dict(orient="records") for p in profiles_sd
            },
            **e2_meta,
        }
        print("\n=== Experiment E2: Training Size ===")
        print(e2_df[["profile", "fraction", "n_train_circuits", "mae_mean", "mae_std"]].to_string(index=False))

    if "E3" in requested:
        logger.info("Running E3: Depth limit...")
        e3_df, break_df = run_e3_depth_limit(cfg, profiles_sd, fast=args.fast)
        summary["E3"] = {
            "breaking_depths": break_df.to_dict(orient="records"),
            "per_depth_rows": e3_df.to_dict(orient="records"),
        }
        print("\n=== Experiment E3: Depth Limit (Breaking Depths) ===")
        print(break_df.to_string(index=False))

    if "E4" in requested:
        logger.info("Running E4: Noise mismatch...")
        e4_df = run_e4_noise_mismatch(args.config, cfg)
        summary["E4"] = {"rows": e4_df.to_dict(orient="records")}
        print("\n=== Experiment E4: Noise Mismatch ===")
        print(
            e4_df[
                [
                    "train_profile",
                    "test_profile",
                    "raw_mae",
                    "mismatch_ml_mae",
                    "retrained_target_mae",
                    "mismatch_penalty_mae",
                ]
            ].to_string(index=False)
        )

    if "E5" in requested:
        logger.info("Running E5: Finite shots...")
        e5_df = run_e5_finite_shots(args.config, cfg)
        summary["E5"] = {"rows": e5_df.to_dict(orient="records")}
        print("\n=== Experiment E5: Finite Shots ===")
        print(e5_df.to_string(index=False))

    findings = _build_findings(summary)
    summary["findings"] = findings
    summary["runtime_seconds"] = round(time.perf_counter() - overall_start, 3)

    summary_path = Path(cfg["paths"]["results"]) / "tables" / "experiments_summary.json"
    save_json(summary, summary_path)

    print("\n=== Stage 4 Experiment Findings ===")
    for item in findings:
        print(f"- {item}")
    logger.info("Saved combined experiment summary to %s (%.2fs).", summary_path, summary["runtime_seconds"])


if __name__ == "__main__":
    main()

