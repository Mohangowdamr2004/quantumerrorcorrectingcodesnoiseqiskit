"""Utility helpers for logging, directory creation, JSON serialization, and timestamps.

Why this module exists:
Keeping filesystem and logging boilerplate in one place avoids duplicating
directory-creation and JSON-saving code across dataset generation, validation,
and future ML/mitigation scripts.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the project logger.

    Why: Using Python's standard logging module gives consistent timestamps and
    severity levels across CLI scripts and library code without mixing ad-hoc prints.
    """
    logger = logging.getLogger("qc_project")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and any missing parents) if it does not already exist.

    Why: Output scripts should safely write CSVs, metadata, and plots without
    crashing on a fresh clone where empty output folders may not exist yet.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Write a dictionary to a formatted JSON file, creating parent folders if needed.

    Why: Metadata snapshots (seed, package versions, config) make every dataset
    reproducible and auditable long after it was generated.
    """
    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
    return output_path


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO-8601 string.

    Why: Recording UTC timestamps avoids local-timezone ambiguity in saved metadata.
    """
    return datetime.now(timezone.utc).isoformat()


def profile_paths(cfg: dict[str, Any], profile: str) -> dict[str, Path]:
    """Return profile-scoped output directories derived from config.paths.

    Why: Isolating models, tables, figures, and processed subsets under
    ``<base>/<profile>/`` ensures running a new noise profile (like 'realistic')
    never overwrites the saved 'default' profile artifacts, while raw CSVs
    stay at ``data/raw/<profile>_*.csv``.
    """
    paths_cfg = cfg["paths"]
    return {
        "raw": Path(paths_cfg["raw"]),
        "processed": Path(paths_cfg["processed"]) / profile,
        "models": Path(paths_cfg["models"]) / profile,
        "tables": Path(paths_cfg["results"]) / "tables" / profile,
        "figures": Path(paths_cfg["figures"]) / profile,
    }

