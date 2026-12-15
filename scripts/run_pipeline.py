"""End-to-end orchestrator running all stages for any configured noise profile.

Why this script exists:
Running a new noise profile like 'realistic' requires executing dataset
generation, ML tuning/evaluation, and Mitiq baseline tuning/evaluation/comparison
in strict sequence. Orchestrating them in one script with fail-fast error
handling, optional --skip-existing resume support, and stage-by-stage timing
keeps multi-profile experiments reproducible and easy to inspect.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.utils import profile_paths, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the full per-profile pipeline runner."""
    parser = argparse.ArgumentParser(
        description="Run dataset -> ML -> baselines -> comparison for a noise profile."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        required=True,
        help="Noise profile name from config.yaml.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Pass --fast to ML and baseline stages (for tests only).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip stages whose primary output artifacts already exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Execute each pipeline stage in order, stopping on first failure."""
    args = parse_args(argv)
    logger = setup_logging()

    cfg = load_config(args.config)
    profile = args.profile
    if profile not in cfg["noise_profiles"]:
        raise ValueError(
            f"Unknown noise profile {profile!r}; available: {list(cfg['noise_profiles'].keys())}"
        )

    p_paths = profile_paths(cfg, profile)
    fast_flag = ["--fast"] if args.fast else []

    stages: list[tuple[str, list[str], list[Path]]] = [
        (
            "generate_dataset",
            [
                sys.executable,
                "scripts/generate_dataset.py",
                "--config",
                args.config,
                "--profile",
                profile,
                "--splits",
                "train",
                "test",
            ],
            [
                p_paths["raw"] / f"{profile}_train.csv",
                p_paths["raw"] / f"{profile}_test.csv",
            ],
        ),
        (
            "train_models",
            [
                sys.executable,
                "scripts/train_models.py",
                "--config",
                args.config,
                "--profile",
                profile,
                *fast_flag,
            ],
            [
                p_paths["tables"] / "best_params.json",
                p_paths["models"] / "best_model.pkl",
            ],
        ),
        (
            "evaluate_models",
            [
                sys.executable,
                "scripts/evaluate_models.py",
                "--config",
                args.config,
                "--profile",
                profile,
                *fast_flag,
            ],
            [p_paths["tables"] / "test_results.csv"],
        ),
        (
            "tune_baselines",
            [
                sys.executable,
                "scripts/tune_baselines.py",
                "--config",
                args.config,
                "--profile",
                profile,
                *fast_flag,
            ],
            [p_paths["tables"] / "baseline_params.json"],
        ),
        (
            "run_baselines",
            [
                sys.executable,
                "scripts/run_baselines.py",
                "--config",
                args.config,
                "--profile",
                profile,
                *fast_flag,
            ],
            [p_paths["processed"] / f"baselines_{profile}_test.csv"],
        ),
        (
            "compare_methods",
            [
                sys.executable,
                "scripts/compare_methods.py",
                "--config",
                args.config,
                "--profile",
                profile,
                *fast_flag,
            ],
            [p_paths["tables"] / "final_comparison.csv"],
        ),
    ]

    timings: list[tuple[str, str, float]] = []
    overall_start = time.perf_counter()

    for stage_name, cmd, expected_outputs in stages:
        if args.skip_existing and all(p.exists() for p in expected_outputs):
            logger.info("Skipping stage '%s' (outputs already exist).", stage_name)
            timings.append((stage_name, "SKIPPED", 0.0))
            continue

        logger.info("Running stage '%s': %s", stage_name, " ".join(cmd))
        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        elapsed = time.perf_counter() - t0
        if result.returncode != 0:
            timings.append((stage_name, f"FAILED (exit {result.returncode})", elapsed))
            print("\n=== Pipeline Stage Timings (Stopped on Failure) ===")
            for s_name, status, sec in timings:
                print(f"{s_name:<18} | {status:<18} | {sec:8.2f}s")
            sys.exit(result.returncode)

        timings.append((stage_name, "DONE", elapsed))

    total_elapsed = time.perf_counter() - overall_start
    print(f"\n=== Pipeline Stage Timings (profile={profile}) ===")
    for s_name, status, sec in timings:
        print(f"{s_name:<18} | {status:<18} | {sec:8.2f}s")
    print(f"{'TOTAL':<18} | {'DONE':<18} | {total_elapsed:8.2f}s")


if __name__ == "__main__":
    main()

