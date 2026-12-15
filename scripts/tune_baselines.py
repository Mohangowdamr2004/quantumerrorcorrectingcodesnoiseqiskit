"""Tune ZNE and CDR baseline hyperparameters on train validation depths only.

Why this script exists:
Just like ML models, ZNE (scale-factor set, extrapolator) and CDR
(num_training_circuits, fraction_non_clifford) have choices that affect accuracy.
Tuning them strictly on the shallow validation split (top holdout depths of
train) ensures test evaluation remains unbiased.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_utils import (
    plot_cdr_tuning_heatmap,
    plot_zne_tuning_heatmap,
    sample_per_depth,
    select_best_baseline_row,
)
from src.cdr_baseline import derive_cdr_seed, run_cdr_single
from src.config_loader import load_config
from src.executors import ideal_executor, noisy_executor, qasm_to_circuit, verify_qasm_roundtrip
from src.utils import ensure_dir, profile_paths, save_json, setup_logging, utc_timestamp
from src.validation import make_depth_holdout_split, validate_dataset_frame
from src.zne_baseline import evaluate_zne_grid_for_circuit

_ZNE_COMPLEXITY = {"linear": 0, "richardson": 1, "poly2": 2, "exponential": 3}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for baseline hyperparameter tuning."""
    parser = argparse.ArgumentParser(
        description="Tune ZNE and CDR baselines on train validation depths only."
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
        help="Use reduced grid and subset size from baselines.fast (for tests).",
    )
    return parser.parse_args(argv)


def _evaluate_circuit_chunk(
    rows_chunk: list[dict[str, Any]],
    cfg: dict[str, Any],
    profile_name: str,
    scale_factor_sets: list[list[float]],
    extrapolators: list[str],
    cdr_grid: list[tuple[int, float]],
    run_zne: bool,
    run_cdr: bool,
) -> list[dict[str, Any]]:
    """Worker function: build simulators inside worker process and run ZNE/CDR grid."""
    noisy_exec = noisy_executor(cfg, profile_name=profile_name)
    ideal_exec = ideal_executor(cfg)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    fold_method = str(cfg["baselines"]["zne"]["fold"])
    cdr_fit = str(cfg["baselines"]["cdr"]["fit"])
    config_seed = int(cfg["project"]["seed"])

    out: list[dict[str, Any]] = []
    for row in rows_chunk:
        qc = qasm_to_circuit(row["circuit_qasm"])
        ideal_val = float(row["ideal_target"])
        entry: dict[str, Any] = {
            "id": row["id"],
            "depth": int(row["depth"]),
            "ideal_target": ideal_val,
            "zne": {},
            "cdr": {},
        }
        if run_zne:
            zne_res, _ = evaluate_zne_grid_for_circuit(
                circuit=qc,
                noisy_exec=noisy_exec,
                scale_factor_sets=scale_factor_sets,
                extrapolators=extrapolators,
                fold_method=fold_method,
                clip=clip,
            )
            entry["zne"] = zne_res

        if run_cdr:
            cdr_res: dict[tuple[int, float], dict[str, Any]] = {}
            for n_train, frac in cdr_grid:
                cdr_seed = derive_cdr_seed(
                    config_seed=config_seed,
                    circuit_key=row["id"],
                    num_training_circuits=n_train,
                    fraction_non_clifford=frac,
                )
                cdr_res[(int(n_train), float(frac))] = run_cdr_single(
                    circuit=qc,
                    noisy_exec=noisy_exec,
                    ideal_exec=ideal_exec,
                    num_training_circuits=int(n_train),
                    fraction_non_clifford=float(frac),
                    fit_type=cdr_fit,
                    cdr_seed=cdr_seed,
                    clip=clip,
                )
            entry["cdr"] = cdr_res

        out.append(entry)
    return out


def main(argv: list[str] | None = None) -> None:
    """Tune ZNE and CDR on train validation depths and write baseline_params.json."""
    args = parse_args(argv)
    logger = setup_logging()
    overall_start = time.perf_counter()

    cfg = load_config(args.config)
    base_cfg = cfg["baselines"]
    profile_name = args.profile or cfg["active_noise_profile"]
    if profile_name not in cfg["noise_profiles"]:
        raise ValueError(f"Unknown noise profile {profile_name!r}.")
    p_paths = profile_paths(cfg, profile_name)

    # Load ONLY the train CSV (test CSV must never be touched during tuning).
    train_csv_path = p_paths["raw"] / f"{profile_name}_train.csv"
    if not train_csv_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {train_csv_path}")

    train_df = pd.read_csv(train_csv_path)
    validate_dataset_frame(train_df, cfg)
    checked_rows = verify_qasm_roundtrip(train_df, cfg)
    logger.info("QASM3 round-trip check PASSED on first %d train rows.", checked_rows)

    holdout_top = int(cfg["ml"]["validation"]["holdout_top_depths"])
    _, _, val_mask = make_depth_holdout_split(train_df, holdout_top_depths=holdout_top)
    val_df = train_df.loc[val_mask].reset_index(drop=True)

    if args.fast:
        fast_cfg = base_cfg["fast"]
        tuning_per_depth = int(fast_cfg["tuning_per_depth"])
        scale_factor_sets = fast_cfg["scale_factor_sets"]
        extrapolators = fast_cfg["extrapolators"]
        n_train_list = fast_cfg["num_training_circuits"]
        frac_list = fast_cfg["fraction_non_clifford"]
    else:
        tuning_per_depth = int(base_cfg["subset"]["tuning_per_depth"])
        scale_factor_sets = base_cfg["zne"]["scale_factor_sets"]
        extrapolators = base_cfg["zne"]["extrapolators"]
        n_train_list = base_cfg["cdr"]["num_training_circuits"]
        frac_list = base_cfg["cdr"]["fraction_non_clifford"]

    seed = int(cfg["project"]["seed"])
    tuning_df = sample_per_depth(val_df, per_depth=tuning_per_depth, seed=seed)
    val_depths = sorted(int(d) for d in tuning_df["depth"].unique())
    logger.info(
        "Tuning baselines on %d validation circuits (depths %s, %d per depth) | fast=%s",
        len(tuning_df),
        val_depths,
        tuning_per_depth,
        args.fast,
    )

    methods = set(base_cfg["methods"])
    run_zne = "zne" in methods
    run_cdr = "cdr" in methods
    cdr_grid = [(int(n), float(f)) for n in n_train_list for f in frac_list]

    rows_records = tuning_df[["id", "depth", "ideal_target", "circuit_qasm"]].to_dict("records")
    n_jobs = int(base_cfg["n_jobs"])
    n_workers = os.cpu_count() or 1 if n_jobs < 0 else min(n_jobs, len(rows_records))
    n_chunks = max(1, min(n_workers, len(rows_records)))
    chunks = [list(chunk) for chunk in np.array_split(np.array(rows_records, dtype=object), n_chunks)]

    if n_jobs == 1 or n_chunks == 1:
        chunk_outputs = [
            _evaluate_circuit_chunk(
                c,
                cfg,
                profile_name,
                scale_factor_sets,
                extrapolators,
                cdr_grid,
                run_zne,
                run_cdr,
            )
            for c in chunks
        ]
    else:
        chunk_outputs = Parallel(n_jobs=n_jobs)(
            delayed(_evaluate_circuit_chunk)(
                c,
                cfg,
                profile_name,
                scale_factor_sets,
                extrapolators,
                cdr_grid,
                run_zne,
                run_cdr,
            )
            for c in chunks
        )

    all_circuit_results = [item for chunk in chunk_outputs for item in chunk]
    y_ideal = np.array([item["ideal_target"] for item in all_circuit_results], dtype=float)

    tuning_rows: list[dict[str, Any]] = []

    if run_zne:
        for sf_set in scale_factor_sets:
            sf_tuple = tuple(float(sf) for sf in sf_set)
            sf_label = str([int(x) if float(x).is_integer() else float(x) for x in sf_tuple])
            for ext in extrapolators:
                preds = np.array(
                    [item["zne"][(sf_tuple, ext)]["pred"] for item in all_circuit_results],
                    dtype=float,
                )
                n_execs = np.array(
                    [item["zne"][(sf_tuple, ext)]["n_exec"] for item in all_circuit_results],
                    dtype=float,
                )
                valid_mask = np.isfinite(preds)
                n_valid = int(np.sum(valid_mask))
                n_fail = int(len(preds) - n_valid)
                mae = (
                    float(mean_absolute_error(y_ideal[valid_mask], preds[valid_mask]))
                    if n_valid > 0
                    else float("nan")
                )
                tuning_rows.append(
                    {
                        "method": "zne",
                        "config_label": f"zne|{sf_label}|{ext}",
                        "scale_factors": list(sf_tuple),
                        "scale_factors_label": sf_label,
                        "extrapolator": ext,
                        "num_training_circuits": np.nan,
                        "fraction_non_clifford": np.nan,
                        "mae": mae,
                        "mean_noisy_exec": float(np.mean(n_execs)),
                        "n_total": int(len(preds)),
                        "n_valid": n_valid,
                        "n_failures": n_fail,
                        "complexity_rank": _ZNE_COMPLEXITY.get(ext, 99),
                    }
                )

    if run_cdr:
        for n_train, frac in cdr_grid:
            preds = np.array(
                [item["cdr"][(n_train, frac)]["pred"] for item in all_circuit_results],
                dtype=float,
            )
            n_execs = np.array(
                [item["cdr"][(n_train, frac)]["n_exec"] for item in all_circuit_results],
                dtype=float,
            )
            valid_mask = np.isfinite(preds)
            n_valid = int(np.sum(valid_mask))
            n_fail = int(len(preds) - n_valid)
            mae = (
                float(mean_absolute_error(y_ideal[valid_mask], preds[valid_mask]))
                if n_valid > 0
                else float("nan")
            )
            tuning_rows.append(
                {
                    "method": "cdr",
                    "config_label": f"cdr|nt={n_train}|f={frac}",
                    "scale_factors": np.nan,
                    "scale_factors_label": "",
                    "extrapolator": "",
                    "num_training_circuits": int(n_train),
                    "fraction_non_clifford": float(frac),
                    "mae": mae,
                    "mean_noisy_exec": float(np.mean(n_execs)),
                    "n_total": int(len(preds)),
                    "n_valid": n_valid,
                    "n_failures": n_fail,
                    "complexity_rank": float(frac),
                }
            )

    results_df = pd.DataFrame(tuning_rows)
    tables_dir = ensure_dir(p_paths["tables"])
    tuning_csv_path = tables_dir / "baseline_tuning.csv"
    results_df.to_csv(tuning_csv_path, index=False)

    chosen_zne: dict[str, Any] | None = None
    if run_zne:
        best_zne = select_best_baseline_row(results_df, "zne")
        chosen_zne = {
            "config_label": str(best_zne["config_label"]),
            "fold": str(base_cfg["zne"]["fold"]),
            "scale_factors": [float(v) for v in best_zne["scale_factors"]],
            "extrapolator": str(best_zne["extrapolator"]),
            "val_mae": float(best_zne["mae"]),
            "mean_noisy_exec": float(best_zne["mean_noisy_exec"]),
            "n_failures": int(best_zne["n_failures"]),
        }

    chosen_cdr: dict[str, Any] | None = None
    if run_cdr:
        best_cdr = select_best_baseline_row(results_df, "cdr")
        chosen_cdr = {
            "config_label": str(best_cdr["config_label"]),
            "num_training_circuits": int(best_cdr["num_training_circuits"]),
            "fraction_non_clifford": float(best_cdr["fraction_non_clifford"]),
            "fit": str(base_cfg["cdr"]["fit"]),
            "val_mae": float(best_cdr["mae"]),
            "mean_noisy_exec": float(best_cdr["mean_noisy_exec"]),
            "n_failures": int(best_cdr["n_failures"]),
        }

    # Write baseline_params.json BEFORE anything touches test data.
    params_path = tables_dir / "baseline_params.json"
    save_json(
        {
            "timestamp": utc_timestamp(),
            "profile": profile_name,
            "fast_mode": bool(args.fast),
            "seed": seed,
            "validation_depths": val_depths,
            "n_tuning_circuits": int(len(tuning_df)),
            "chosen_zne": chosen_zne,
            "chosen_cdr": chosen_cdr,
            "all_tuning_results": results_df.drop(columns=["complexity_rank"]).to_dict(
                orient="records"
            ),
        },
        params_path,
    )

    figures_dir = ensure_dir(p_paths["figures"])
    if run_zne:
        plot_zne_tuning_heatmap(
            results_df[results_df["method"] == "zne"],
            figures_dir / f"{profile_name}_zne_tuning_heatmap.html",
        )
    if run_cdr:
        plot_cdr_tuning_heatmap(
            results_df[results_df["method"] == "cdr"],
            figures_dir / f"{profile_name}_cdr_tuning_heatmap.html",
        )

    elapsed = time.perf_counter() - overall_start
    print("\n=== Baseline Tuning Summary ===")
    print(f"Tuning runtime: {elapsed:.2f}s | circuits={len(tuning_df)} | depths={val_depths}")
    if chosen_zne:
        print(
            f"Best ZNE: {chosen_zne['config_label']} -> val_mae={chosen_zne['val_mae']:.5f} "
            f"(failures={chosen_zne['n_failures']}/{len(tuning_df)})"
        )
    if chosen_cdr:
        print(
            f"Best CDR: {chosen_cdr['config_label']} -> val_mae={chosen_cdr['val_mae']:.5f} "
            f"(failures={chosen_cdr['n_failures']}/{len(tuning_df)})"
        )
    print(
        results_df[["method", "config_label", "mae", "mean_noisy_exec", "n_valid", "n_failures"]]
        .sort_values(["method", "mae"])
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

