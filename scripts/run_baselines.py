"""Run the chosen ZNE and CDR baseline configurations on the test subset.

Why this script exists:
Running ZNE and CDR without loading ANY ideal_* columns guarantees that neither
baseline can accidentally leak ground-truth test answers. Incremental CSV saving
supports resuming cleanly if interrupted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_utils import sample_per_depth
from src.cdr_baseline import derive_cdr_seed, run_cdr_single
from src.config_loader import load_config
from src.executors import ideal_executor, noisy_executor, qasm_to_circuit
from src.utils import ensure_dir, profile_paths, setup_logging
from src.zne_baseline import run_zne_single

_OUTPUT_COLUMNS = [
    "id",
    "depth",
    "noisy_target",
    "zne_pred",
    "cdr_pred",
    "zne_n_exec",
    "cdr_n_exec",
    "zne_error",
    "cdr_error",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for running baselines on the test subset."""
    parser = argparse.ArgumentParser(
        description="Run tuned ZNE and CDR baselines on the test subset."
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
        help="Use reduced test_per_depth from baselines.fast (for tests).",
    )
    return parser.parse_args(argv)


def _run_chunk_on_test(
    rows_chunk: list[dict[str, Any]],
    cfg: dict[str, Any],
    profile_name: str,
    chosen_zne: dict[str, Any] | None,
    chosen_cdr: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], float, float]:
    """Worker function: evaluate chosen ZNE and CDR on a chunk of test rows."""
    noisy_exec = noisy_executor(cfg, profile_name=profile_name)
    ideal_exec = ideal_executor(cfg)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    config_seed = int(cfg["project"]["seed"])

    zne_elapsed = 0.0
    cdr_elapsed = 0.0
    out_rows: list[dict[str, Any]] = []

    for row in rows_chunk:
        qc = qasm_to_circuit(row["circuit_qasm"])
        zne_pred = float("nan")
        zne_n_exec = 0
        zne_err = ""
        if chosen_zne is not None:
            t0 = time.perf_counter()
            z_res = run_zne_single(
                circuit=qc,
                noisy_exec=noisy_exec,
                scale_factors=chosen_zne["scale_factors"],
                extrapolator=chosen_zne["extrapolator"],
                fold_method=chosen_zne["fold"],
                clip=clip,
            )
            zne_elapsed += time.perf_counter() - t0
            zne_pred = float(z_res["pred"])
            zne_n_exec = int(z_res["n_exec"])
            zne_err = z_res["error"] or ""

        cdr_pred = float("nan")
        cdr_n_exec = 0
        cdr_err = ""
        if chosen_cdr is not None:
            t0 = time.perf_counter()
            cdr_seed = derive_cdr_seed(
                config_seed=config_seed,
                circuit_key=row["id"],
                num_training_circuits=chosen_cdr["num_training_circuits"],
                fraction_non_clifford=chosen_cdr["fraction_non_clifford"],
            )
            c_res = run_cdr_single(
                circuit=qc,
                noisy_exec=noisy_exec,
                ideal_exec=ideal_exec,
                num_training_circuits=int(chosen_cdr["num_training_circuits"]),
                fraction_non_clifford=float(chosen_cdr["fraction_non_clifford"]),
                fit_type=chosen_cdr["fit"],
                cdr_seed=cdr_seed,
                clip=clip,
            )
            cdr_elapsed += time.perf_counter() - t0
            cdr_pred = float(c_res["pred"])
            cdr_n_exec = int(c_res["n_exec"])
            cdr_err = c_res["error"] or ""

        out_rows.append(
            {
                "id": row["id"],
                "depth": int(row["depth"]),
                "noisy_target": float(row["noisy_target"]),
                "zne_pred": zne_pred,
                "cdr_pred": cdr_pred,
                "zne_n_exec": zne_n_exec,
                "cdr_n_exec": cdr_n_exec,
                "zne_error": zne_err,
                "cdr_error": cdr_err,
            }
        )

    return out_rows, zne_elapsed, cdr_elapsed


def main(argv: list[str] | None = None) -> None:
    """Run tuned ZNE and CDR on the deterministic test subset with resume support."""
    args = parse_args(argv)
    logger = setup_logging()
    overall_start = time.perf_counter()

    cfg = load_config(args.config)
    base_cfg = cfg["baselines"]
    profile_name = args.profile or cfg["active_noise_profile"]
    p_paths = profile_paths(cfg, profile_name)

    params_path = p_paths["tables"] / "baseline_params.json"
    if not params_path.exists():
        logger.error(
            "Refusing to run baselines: %s does not exist. Run scripts/tune_baselines.py first.",
            params_path,
        )
        sys.exit(1)

    with params_path.open("r", encoding="utf-8") as handle:
        baseline_params = json.load(handle)

    print(f"Loaded baseline tuning params from {params_path}")
    print(f"Tuning timestamp (pre-test): {baseline_params['timestamp']}")

    chosen_zne = baseline_params.get("chosen_zne")
    chosen_cdr = baseline_params.get("chosen_cdr")

    # Load test CSV using ONLY non-ideal columns so ideal_* is never even read.
    test_csv_path = p_paths["raw"] / f"{profile_name}_test.csv"
    if not test_csv_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_csv_path}")

    test_df = pd.read_csv(
        test_csv_path,
        usecols=["id", "depth", "noisy_target", "circuit_qasm"],
    )

    per_depth = (
        base_cfg["fast"]["test_per_depth"]
        if args.fast
        else base_cfg["subset"]["test_per_depth"]
    )
    seed = int(cfg["project"]["seed"])
    subset_df = sample_per_depth(test_df, per_depth=per_depth, seed=seed)

    processed_dir = ensure_dir(p_paths["processed"])
    subset_ids_path = processed_dir / f"baseline_subset_{profile_name}_test.csv"
    subset_df[["id", "depth"]].to_csv(subset_ids_path, index=False)
    logger.info(
        "Selected %d test circuits across %d depths; saved IDs to %s.",
        len(subset_df),
        subset_df["depth"].nunique(),
        subset_ids_path,
    )

    out_csv_path = processed_dir / f"baselines_{profile_name}_test.csv"
    done_ids: set[str] = set()
    if out_csv_path.exists():
        existing_df = pd.read_csv(out_csv_path)
        done_ids = set(existing_df["id"].astype(str).tolist())
        logger.info("Resuming from %s (%d IDs already complete).", out_csv_path, len(done_ids))
    else:
        pd.DataFrame(columns=_OUTPUT_COLUMNS).to_csv(out_csv_path, index=False)

    remaining_df = subset_df[~subset_df["id"].astype(str).isin(done_ids)].reset_index(drop=True)
    total_zne_time = 0.0
    total_cdr_time = 0.0

    if remaining_df.empty:
        logger.info("All %d subset IDs already present in %s; skipping simulation.", len(subset_df), out_csv_path)
    else:
        n_jobs = int(base_cfg["n_jobs"])
        # Process depth-by-depth and append incrementally so partial progress is saved.
        for depth in sorted(int(d) for d in remaining_df["depth"].unique()):
            depth_rows = remaining_df[remaining_df["depth"] == depth].to_dict("records")
            n_workers = os.cpu_count() or 1 if n_jobs < 0 else min(n_jobs, len(depth_rows))
            n_chunks = max(1, min(n_workers, len(depth_rows)))
            chunks = [
                list(c) for c in np.array_split(np.array(depth_rows, dtype=object), n_chunks)
            ]

            if n_jobs == 1 or n_chunks == 1:
                chunk_results = [
                    _run_chunk_on_test(c, cfg, profile_name, chosen_zne, chosen_cdr)
                    for c in chunks
                ]
            else:
                chunk_results = Parallel(n_jobs=n_jobs)(
                    delayed(_run_chunk_on_test)(c, cfg, profile_name, chosen_zne, chosen_cdr)
                    for c in chunks
                )

            batch_rows: list[dict[str, Any]] = []
            for rows_part, z_t, c_t in chunk_results:
                batch_rows.extend(rows_part)
                total_zne_time += z_t
                total_cdr_time += c_t

            batch_df = pd.DataFrame(batch_rows, columns=_OUTPUT_COLUMNS)
            batch_df.to_csv(out_csv_path, mode="a", header=False, index=False)
            logger.info(
                "Depth %d: appended %d rows to %s.", depth, len(batch_df), out_csv_path
            )

    # Sort output consistently by subset order and summarize failures.
    final_df = pd.read_csv(out_csv_path)
    order_map = {cid: idx for idx, cid in enumerate(subset_df["id"].astype(str).tolist())}
    final_df["_order"] = final_df["id"].astype(str).map(order_map)
    final_df = (
        final_df.dropna(subset=["_order"])
        .sort_values("_order")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    final_df.to_csv(out_csv_path, index=False)

    zne_failures = int(final_df["zne_pred"].isna().sum()) if chosen_zne else 0
    cdr_failures = int(final_df["cdr_pred"].isna().sum()) if chosen_cdr else 0
    wall_elapsed = time.perf_counter() - overall_start

    print("\n=== Baseline Test Execution Summary ===")
    print(f"Total wall time: {wall_elapsed:.2f}s (worker ZNE CPU={total_zne_time:.2f}s, worker CDR CPU={total_cdr_time:.2f}s)")
    print(f"Rows in {out_csv_path}: {len(final_df)}")
    print(f"Failure counts: ZNE={zne_failures}, CDR={cdr_failures}")


if __name__ == "__main__":
    main()

