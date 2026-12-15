"""CLI script to generate noisy/ideal quantum expectation-value datasets.

Why this script exists:
Running dataset generation from a dedicated CLI script keeps simulation logic
separate from configuration and records full metadata (package versions, seed,
timing, and config snapshot) alongside the generated CSV files.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is importable when running `python scripts/generate_dataset.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.dataset import build_dataset
from src.utils import ensure_dir, save_json, setup_logging, utc_timestamp


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate paired noisy and ideal quantum expectation datasets."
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
        help="Noise profile name from config (defaults to active_noise_profile).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "test"],
        choices=["train", "test"],
        help="Which dataset splits to generate (default: train test).",
    )
    return parser.parse_args(argv)


def _package_versions() -> dict[str, str]:
    """Collect installed versions of core simulation and data packages."""
    packages = ["qiskit", "qiskit-aer", "numpy", "pandas"]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def main(argv: list[str] | None = None) -> None:
    """Load config, simulate requested splits, and save CSVs plus metadata JSON."""
    args = parse_args(argv)
    logger = setup_logging()

    cfg = load_config(args.config)
    profile_name = args.profile or cfg["active_noise_profile"]
    if profile_name not in cfg["noise_profiles"]:
        raise ValueError(
            f"Profile {profile_name!r} not found in config noise_profiles: "
            f"{list(cfg['noise_profiles'].keys())}"
        )

    raw_dir = ensure_dir(cfg["paths"]["raw"])
    logger.info(
        "Starting dataset generation | profile=%s | splits=%s | seed=%d",
        profile_name,
        args.splits,
        cfg["project"]["seed"],
    )

    overall_start = time.perf_counter()
    row_counts: dict[str, int] = {}
    split_durations: dict[str, float] = {}

    for split_name in args.splits:
        split_start = time.perf_counter()
        df = build_dataset(cfg=cfg, split_name=split_name, profile_name=profile_name)
        split_elapsed = time.perf_counter() - split_start

        csv_path = raw_dir / f"{profile_name}_{split_name}.csv"
        df.to_csv(csv_path, index=False)

        row_counts[split_name] = int(len(df))
        split_durations[split_name] = round(split_elapsed, 3)
        logger.info(
            "Saved %d rows to %s in %.2fs.",
            len(df),
            csv_path,
            split_elapsed,
        )

    total_elapsed = time.perf_counter() - overall_start
    meta: dict[str, Any] = {
        "generated_at_utc": utc_timestamp(),
        "profile": profile_name,
        "splits_generated": list(args.splits),
        "seed": cfg["project"]["seed"],
        "row_counts": row_counts,
        "total_rows": sum(row_counts.values()),
        "generation_time_seconds": round(total_elapsed, 3),
        "split_generation_time_seconds": split_durations,
        "package_versions": _package_versions(),
        "config_snapshot": cfg,
    }

    meta_path = raw_dir / f"{profile_name}_meta.json"
    save_json(meta, meta_path)
    logger.info(
        "Saved metadata to %s. Total generation time: %.2fs.",
        meta_path,
        total_elapsed,
    )


if __name__ == "__main__":
    main()

