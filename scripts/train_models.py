"""Train, tune, and select ML error-mitigation models using depth-holdout validation.

Why this script exists:
Models must be tuned and selected strictly on shallow circuits (train split)
without ever touching test circuits (deeper circuits). Using depth-holdout
validation mimics extrapolating to unseen depths during selection, and saving
best_params.json creates an auditable boundary before test evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.features import build_features
from src.models import (
    MitigationModel,
    build_model_metadata,
    build_param_distributions,
    build_pipeline,
    build_target,
    compute_file_hash,
    fit_global_rescale_k,
    predict_global_rescale,
    save_model,
)
from src.plotting import (
    plot_learning_curve,
    plot_train_val_gap,
    plot_validation_heatmap,
)
from src.utils import ensure_dir, profile_paths, save_json, setup_logging, utc_timestamp
from src.validation import (
    compute_random_kfold_cv_mae,
    make_depth_holdout_split,
    validate_dataset_frame,
)

# Simpler model families win ties when validation MAE differs by < 1e-4.
SIMPLICITY_ORDER = ("ridge", "hist_gb", "random_forest", "mlp")
TIE_BREAK_TOL = 1.0e-4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stage 2 model training."""
    parser = argparse.ArgumentParser(
        description="Tune and select ML error-mitigation models on train split only."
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
        help="Use reduced n_iter and seeds from ml.fast (intended for quick tests).",
    )
    return parser.parse_args(argv)


def _select_winner_row(df: pd.DataFrame) -> pd.Series:
    """Pick the row with lowest val_mae, breaking near-ties (<1e-4) by simplicity."""
    min_val = float(df["val_mae"].min())
    near_best = df[df["val_mae"] <= min_val + TIE_BREAK_TOL].copy()
    near_best["_simplicity_rank"] = near_best["family"].map(
        {fam: idx for idx, fam in enumerate(SIMPLICITY_ORDER)}
    )
    near_best = near_best.sort_values(["_simplicity_rank", "val_mae"])
    return near_best.iloc[0]


def _json_safe_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy/tuple hyperparameter values into JSON-serializable types."""
    clean: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, tuple):
            clean[k] = list(v)
        elif isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean[k] = float(v)
        else:
            clean[k] = v
    return clean


def _restore_sklearn_params(params: dict[str, Any]) -> dict[str, Any]:
    """Restore JSON-loaded parameter lists like hidden_layer_sizes back to tuples."""
    restored: dict[str, Any] = {}
    for k, v in params.items():
        if k.endswith("hidden_layer_sizes") and isinstance(v, list):
            restored[k] = tuple(int(x) for x in v)
        else:
            restored[k] = v
    return restored


def main(argv: list[str] | None = None) -> None:
    """Run hyperparameter search, depth-holdout selection, refitting, and plots."""
    args = parse_args(argv)
    logger = setup_logging()
    overall_start = time.perf_counter()

    cfg = load_config(args.config)
    ml_cfg = cfg["ml"]
    profile_name = args.profile or cfg["active_noise_profile"]
    if profile_name not in cfg["noise_profiles"]:
        raise ValueError(f"Unknown noise profile {profile_name!r}.")

    p_paths = profile_paths(cfg, profile_name)
    # Load ONLY the training CSV (test CSV must never be touched here).
    train_csv_path = p_paths["raw"] / f"{profile_name}_train.csv"
    if not train_csv_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_csv_path}")

    train_df = pd.read_csv(train_csv_path)
    validate_dataset_frame(train_df, cfg)
    data_hash = compute_file_hash(train_csv_path)

    seed = int(cfg["project"]["seed"])
    clip = (float(ml_cfg["clip"][0]), float(ml_cfg["clip"][1]))
    n_iter = int(ml_cfg["fast"]["n_iter"] if args.fast else ml_cfg["search"]["n_iter"])
    seeds = [int(s) for s in (ml_cfg["fast"]["seeds"] if args.fast else ml_cfg["seeds"])]
    holdout_top = int(ml_cfg["validation"]["holdout_top_depths"])
    cv_folds = int(ml_cfg["validation"]["cv_folds"])

    predefined_split, fit_mask, val_mask = make_depth_holdout_split(
        train_df, holdout_top_depths=holdout_top
    )
    fit_df = train_df.loc[fit_mask].reset_index(drop=True)
    val_df = train_df.loc[val_mask].reset_index(drop=True)
    train_depth_range = (int(train_df["depth"].min()), int(train_df["depth"].max()))

    logger.info(
        "Loaded %d train rows (depths %d..%d; fit=%d, depth-holdout val=%d) | fast=%s | n_iter=%d",
        len(train_df),
        train_depth_range[0],
        train_depth_range[1],
        len(fit_df),
        len(val_df),
        args.fast,
        n_iter,
    )

    # Search all combinations of feature_set x target_form x model.
    records: list[dict[str, Any]] = []
    best_params_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}

    for feature_set in ml_cfg["feature_sets"]:
        X_all, feature_names = build_features(train_df, feature_set)
        X_fit, _ = build_features(fit_df, feature_set)

        for target_form in ml_cfg["target_forms"]:
            y_all = build_target(train_df, target_form)
            y_fit = build_target(fit_df, target_form)
            y_fit_ideal = fit_df["ideal_target"].to_numpy(dtype=float)
            y_val_ideal = val_df["ideal_target"].to_numpy(dtype=float)

            for family in ml_cfg["models"]:
                combo_start = time.perf_counter()
                combo_name = f"{family}|{feature_set}|{target_form}"

                base_pipe = build_pipeline(family=family, seed=seed, rf_n_jobs=1)
                param_dist = build_param_distributions(family, ml_cfg["search"])

                search = RandomizedSearchCV(
                    estimator=base_pipe,
                    param_distributions=param_dist,
                    n_iter=n_iter,
                    cv=predefined_split,
                    scoring="neg_mean_absolute_error",
                    random_state=seed,
                    n_jobs=-1,
                    refit=False,
                )
                search.fit(X_all, y_all)
                chosen_params = _json_safe_params(search.best_params_)
                restored_params = _restore_sklearn_params(chosen_params)
                best_params_lookup[(family, feature_set, target_form)] = chosen_params

                # Refit best params on fit split only to evaluate clipped train & val MAE.
                fit_pipe = build_pipeline(
                    family=family, seed=seed, params=restored_params, rf_n_jobs=-1
                )
                fit_pipe.fit(X_fit[feature_names], y_fit)
                bundle = MitigationModel(
                    pipeline=fit_pipe,
                    family=family,
                    feature_set=feature_set,
                    target_form=target_form,
                    feature_names=feature_names,
                    clip=clip,
                )
                train_mae = float(mean_absolute_error(y_fit_ideal, bundle.predict(fit_df)))
                val_mae = float(mean_absolute_error(y_val_ideal, bundle.predict(val_df)))

                # Secondary diagnostic: random K-fold CV across all train depths.
                cv_mae = compute_random_kfold_cv_mae(
                    df=train_df,
                    family=family,
                    feature_set=feature_set,
                    target_form=target_form,
                    params=restored_params,
                    cv_folds=cv_folds,
                    seed=seed,
                    clip=clip,
                )

                fit_seconds = time.perf_counter() - combo_start
                records.append(
                    {
                        "combo": combo_name,
                        "family": family,
                        "feature_set": feature_set,
                        "target_form": target_form,
                        "best_params": json.dumps(chosen_params, sort_keys=True),
                        "train_mae": train_mae,
                        "val_mae": val_mae,
                        "cv_mae": cv_mae,
                        "fit_seconds": round(fit_seconds, 3),
                    }
                )
                logger.info(
                    "%-28s | train_mae=%.5f | val_mae=%.5f | cv_mae=%.5f | %.2fs",
                    combo_name,
                    train_mae,
                    val_mae,
                    cv_mae,
                    fit_seconds,
                )

    val_scores_df = pd.DataFrame(records).sort_values("val_mae").reset_index(drop=True)

    # Validation baselines on the exact same holdout validation rows.
    y_val_ideal = val_df["ideal_target"].to_numpy(dtype=float)
    raw_val_mae = float(
        mean_absolute_error(y_val_ideal, val_df["noisy_target"].to_numpy(dtype=float))
    )
    k_fit_only = fit_global_rescale_k(fit_df)
    rescale_val_preds = predict_global_rescale(val_df, k=k_fit_only, clip=clip)
    rescale_val_mae = float(mean_absolute_error(y_val_ideal, rescale_val_preds))
    k_all_train = fit_global_rescale_k(train_df)

    # Select best combination per model family and overall winner.
    best_per_family_rows: list[pd.Series] = []
    best_per_family_dict: dict[str, dict[str, Any]] = {}
    for family in ml_cfg["models"]:
        fam_df = val_scores_df[val_scores_df["family"] == family]
        fam_winner = _select_winner_row(fam_df)
        best_per_family_rows.append(fam_winner)
        fam_key = (
            str(fam_winner["family"]),
            str(fam_winner["feature_set"]),
            str(fam_winner["target_form"]),
        )
        is_stochastic = family != "ridge"
        fam_seeds = seeds if is_stochastic else [seeds[0]]
        model_paths = [
            str(
                p_paths["models"]
                / f"{profile_name}_{family}_{fam_key[1]}_{fam_key[2]}_seed{s}.pkl"
            )
            for s in fam_seeds
        ]
        best_per_family_dict[family] = {
            "combo": str(fam_winner["combo"]),
            "family": family,
            "feature_set": fam_key[1],
            "target_form": fam_key[2],
            "best_params": best_params_lookup[fam_key],
            "train_mae": float(fam_winner["train_mae"]),
            "val_mae": float(fam_winner["val_mae"]),
            "cv_mae": float(fam_winner["cv_mae"]),
            "is_stochastic": is_stochastic,
            "seeds": fam_seeds,
            "model_paths": model_paths,
        }

    best_family_df = pd.DataFrame(best_per_family_rows).reset_index(drop=True)
    overall_row = _select_winner_row(best_family_df)
    winner_family = str(overall_row["family"])
    winner_info = best_per_family_dict[winner_family]

    # Step 5: Write best_params.json BEFORE refitting/evaluating anything on test.
    tables_dir = ensure_dir(p_paths["tables"])
    best_params_path = tables_dir / "best_params.json"
    best_params_payload = {
        "timestamp": utc_timestamp(),
        "profile": profile_name,
        "target_observable": cfg["target_observable"],
        "seed": seed,
        "fast_mode": bool(args.fast),
        "train_depth_range": [train_depth_range[0], train_depth_range[1]],
        "baselines_val": {
            "raw_noisy": {"val_mae": raw_val_mae},
            "global_rescale": {"k_fit_only": k_fit_only, "val_mae": rescale_val_mae},
        },
        "global_rescale_k_all_train": k_all_train,
        "overall_winner": {
            **winner_info,
            "best_model_path": str(p_paths["models"] / "best_model.pkl"),
        },
        "best_per_family": best_per_family_dict,
        "all_chosen_params": {
            f"{fam}|{fs}|{tf}": params
            for (fam, fs, tf), params in best_params_lookup.items()
        },
        "val_mae_values": {
            row["combo"]: float(row["val_mae"]) for _, row in val_scores_df.iterrows()
        },
    }
    save_json(best_params_payload, best_params_path)
    logger.info("Saved selection decisions to %s.", best_params_path)

    # Step 6: Refit chosen config per family on ALL train rows (across seeds if stochastic).
    models_dir = ensure_dir(p_paths["models"])
    for family, info in best_per_family_dict.items():
        fs = info["feature_set"]
        tf = info["target_form"]
        restored_params = _restore_sklearn_params(info["best_params"])
        X_full, feature_names = build_features(train_df, fs)
        y_full = build_target(train_df, tf)

        seed_train_maes: list[float] = []
        for s, out_path in zip(info["seeds"], info["model_paths"]):
            pipe = build_pipeline(
                family=family, seed=s, params=restored_params, rf_n_jobs=-1
            )
            pipe.fit(X_full, y_full)
            metadata = build_model_metadata(
                cfg=cfg,
                profile_name=profile_name,
                train_depth_range=train_depth_range,
                data_hash=data_hash,
                seed=s,
                extra={
                    "global_rescale_k": k_all_train,
                    "val_mae": info["val_mae"],
                },
            )
            bundle = MitigationModel(
                pipeline=pipe,
                family=family,
                feature_set=fs,
                target_form=tf,
                feature_names=feature_names,
                clip=clip,
                metadata=metadata,
            )
            save_model(bundle, out_path)
            seed_mae = float(
                mean_absolute_error(train_df["ideal_target"].to_numpy(dtype=float), bundle.predict(train_df))
            )
            seed_train_maes.append(seed_mae)

            # Save the overall winner's first-seed bundle as models/best_model.pkl.
            if family == winner_family and s == info["seeds"][0]:
                save_model(bundle, models_dir / "best_model.pkl")

        info["full_train_mae_mean"] = float(np.mean(seed_train_maes))
        info["full_train_mae_std"] = float(np.std(seed_train_maes))

    # Update best_params.json with full-train refit seed summaries.
    save_json(best_params_payload, best_params_path)

    # Step 7: Save validation_scores.csv.
    val_scores_path = tables_dir / "validation_scores.csv"
    val_scores_df.to_csv(val_scores_path, index=False)

    # Step 8: Learning curve for the overall winner across fractions of the fit set.
    win_fs = winner_info["feature_set"]
    win_tf = winner_info["target_form"]
    win_params = _restore_sklearn_params(winner_info["best_params"])
    X_fit_win, win_features = build_features(fit_df, win_fs)
    y_fit_win = build_target(fit_df, win_tf)
    y_fit_ideal = fit_df["ideal_target"].to_numpy(dtype=float)
    y_val_ideal = val_df["ideal_target"].to_numpy(dtype=float)

    lc_rng = np.random.default_rng(seed)
    lc_rows: list[dict[str, Any]] = []
    n_fit_total = len(fit_df)
    for frac in ml_cfg["learning_curve_fractions"]:
        frac_f = float(frac)
        n_sub = max(1, int(round(frac_f * n_fit_total)))
        if n_sub >= n_fit_total:
            sub_idx = np.arange(n_fit_total)
        else:
            sub_idx = np.sort(lc_rng.choice(n_fit_total, size=n_sub, replace=False))

        sub_df = fit_df.iloc[sub_idx]
        pipe = build_pipeline(
            family=winner_family, seed=seeds[0], params=win_params, rf_n_jobs=-1
        )
        pipe.fit(X_fit_win.iloc[sub_idx], y_fit_win[sub_idx])
        lc_bundle = MitigationModel(
            pipeline=pipe,
            family=winner_family,
            feature_set=win_fs,
            target_form=win_tf,
            feature_names=win_features,
            clip=clip,
        )
        lc_train_mae = float(mean_absolute_error(y_fit_ideal[sub_idx], lc_bundle.predict(sub_df)))
        lc_val_mae = float(mean_absolute_error(y_val_ideal, lc_bundle.predict(val_df)))
        lc_rows.append(
            {
                "fraction": frac_f,
                "n_train_samples": int(n_sub),
                "train_mae": lc_train_mae,
                "val_mae": lc_val_mae,
            }
        )

    lc_df = pd.DataFrame(lc_rows)
    lc_path = tables_dir / "learning_curve.csv"
    lc_df.to_csv(lc_path, index=False)

    # Step 9: Save Plotly HTML figures.
    figures_dir = ensure_dir(p_paths["figures"])
    plot_validation_heatmap(
        val_scores_df, figures_dir / f"{profile_name}_val_mae_heatmap.html"
    )
    plot_learning_curve(
        lc_df,
        winner_label=winner_info["combo"],
        output_path=figures_dir / f"{profile_name}_learning_curve.html",
    )
    plot_train_val_gap(
        best_family_df, figures_dir / f"{profile_name}_train_val_gap.html"
    )

    total_runtime = time.perf_counter() - overall_start
    print("\n=== Training & Validation Summary ===")
    print(f"Total runtime: {total_runtime:.2f}s")
    print(f"Baselines (val_mae): raw_noisy={raw_val_mae:.5f}, global_rescale={rescale_val_mae:.5f}")
    print(f"Overall winner: {winner_info['combo']} (val_mae={winner_info['val_mae']:.5f})")
    print("\nTop 5 combinations by depth-holdout validation MAE:")
    print(
        val_scores_df[["combo", "train_mae", "val_mae", "cv_mae", "fit_seconds"]]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

