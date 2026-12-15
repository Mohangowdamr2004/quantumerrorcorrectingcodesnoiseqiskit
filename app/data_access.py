"""Single file-access and schema-validation layer for the Streamlit dashboard.

Why this module exists:
Keeping all disk reads, schema checks, range checks, and Streamlit caching in
one place ensures:
1. No tab ever reads files directly or crashes with a raw stack trace.
2. Every loader validates that data belongs to the selected noise profile.
3. Caching uses TTL from config.yaml and invalidates automatically when files
   are modified on disk.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.models import MitigationModel, compute_file_hash, load_model
from src.utils import profile_paths


@dataclass
class LoadResult:
    """Typed container returned by every dashboard loader.

    Why: Returning a uniform (ok, data, error, file_path, hint) object lets tabs
    display a friendly action card whenever a prerequisite file is missing or
    invalid instead of raising an unhandled Streamlit traceback.
    """

    ok: bool
    data: Any = None
    error: str | None = None
    file_path: str | None = None
    hint: str | None = None


def _ttl_bucket(cfg: dict[str, Any]) -> int:
    """Compute a coarse time bucket from dashboard.data.cache_ttl_seconds."""
    ttl = max(1, int(cfg["dashboard"]["data"]["cache_ttl_seconds"]))
    return int(time.time() // ttl)


def _file_mtime_ns(path: Path) -> int:
    """Return file mtime in nanoseconds so cache invalidates if the file changes."""
    return path.stat().st_mtime_ns if path.exists() else -1


@st.cache_data(show_spinner=False)
def _cached_read_csv(path_str: str, mtime_ns: int, ttl_bucket: int) -> pd.DataFrame:
    """Read a CSV file into a DataFrame cached by path, mtime, and TTL bucket."""
    _ = (mtime_ns, ttl_bucket)
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def _cached_read_json(path_str: str, mtime_ns: int, ttl_bucket: int) -> dict[str, Any]:
    """Read a JSON file into a dict cached by path, mtime, and TTL bucket."""
    _ = (mtime_ns, ttl_bucket)
    with Path(path_str).open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def _cached_load_model(
    model_path_str: str,
    mtime_ns: int,
    expected_profile: str,
    expected_target_obs: str,
) -> MitigationModel:
    """Load a MitigationModel via src.models.load_model without profile mismatch bypass."""
    _ = mtime_ns
    return load_model(
        model_path_str,
        expected_profile=expected_profile,
        expected_target_observable=expected_target_obs,
        allow_profile_mismatch=False,
    )


def _missing_result(
    cfg: dict[str, Any],
    profile: str,
    file_path: Path,
    hint: str,
    reason: str | None = None,
) -> LoadResult:
    """Build a friendly LoadResult error message using the template from config."""
    template = str(cfg["dashboard"]["text"]["missing_file_template"])
    msg = template.format(profile=profile, file_path=str(file_path), hint=hint)
    if reason:
        msg = f"{msg} ({reason})"
    return LoadResult(ok=False, error=msg, file_path=str(file_path), hint=hint)


def _validate_df_schema(
    df: pd.DataFrame,
    required_cols: set[str],
    non_nan_cols: set[str] | None = None,
    expected_profile: str | None = None,
    clip_bounds: tuple[float, float] | None = None,
    tol: float = 0.0,
) -> str | None:
    """Validate DataFrame columns, profile column, NaNs, and optional range bounds."""
    if df.empty:
        return "Table is empty."

    missing = sorted(required_cols - set(df.columns))
    if missing:
        return f"Missing required columns: {missing}"

    check_nan = non_nan_cols if non_nan_cols is not None else required_cols
    present_check = sorted(check_nan & set(df.columns))
    if df[present_check].isna().any().any():
        bad_cols = [c for c in present_check if df[c].isna().any()]
        return f"Unexpected NaN values in columns: {bad_cols}"

    if expected_profile is not None and "noise_profile" in df.columns:
        found_profiles = set(df["noise_profile"].astype(str).unique().tolist())
        if found_profiles != {expected_profile}:
            return (
                f"Wrong profile in CSV: expected {expected_profile!r}, "
                f"found {sorted(found_profiles)}."
            )

    if clip_bounds is not None:
        exp_cols = [
            c for c in df.columns if c.startswith("noisy_") or c.startswith("ideal_")
        ]
        if exp_cols:
            lo, hi = clip_bounds
            min_v = float(df[exp_cols].min().min())
            max_v = float(df[exp_cols].max().max())
            if min_v < lo - tol or max_v > hi + tol:
                return f"Expectation values outside [{lo}, {hi}]: [{min_v:.4f}, {max_v:.4f}]."

    return None


def _load_validated_csv(
    cfg: dict[str, Any],
    profile: str,
    file_path: Path,
    required_cols: set[str],
    hint: str,
    non_nan_cols: set[str] | None = None,
    check_profile_col: bool = False,
    check_clip: bool = False,
) -> LoadResult:
    """Shared CSV loader with existence, caching, and schema validation."""
    if not file_path.exists():
        return _missing_result(cfg, profile, file_path, hint)

    try:
        df = _cached_read_csv(str(file_path), _file_mtime_ns(file_path), _ttl_bucket(cfg))
    except Exception as exc:
        return _missing_result(cfg, profile, file_path, hint, reason=str(exc))

    clip_bounds = (
        (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1])) if check_clip else None
    )
    tol = float(cfg["runtime"]["range_tolerance"])
    err = _validate_df_schema(
        df=df,
        required_cols=required_cols,
        non_nan_cols=non_nan_cols,
        expected_profile=profile if check_profile_col else None,
        clip_bounds=clip_bounds,
        tol=tol,
    )
    if err is not None:
        return _missing_result(cfg, profile, file_path, hint, reason=err)

    return LoadResult(ok=True, data=df, file_path=str(file_path))


def load_final_comparison(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load and validate the profile's final comparison table."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"]["final_comparison"]
    req = {
        "method",
        "mae",
        "ci_low",
        "ci_high",
        "improvement_pct",
        "rmse",
        "bias",
        "noisy_runs_per_value",
    }
    return _load_validated_csv(
        cfg=cfg,
        profile=profile,
        file_path=p_paths["tables"] / fname,
        required_cols=req,
        hint=f"Run Prompt 3/4 pipeline for profile '{profile}' (compare_methods.py).",
    )


def load_final_by_depth(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load and validate the profile's per-depth MAE table."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"]["final_by_depth"]
    return _load_validated_csv(
        cfg=cfg,
        profile=profile,
        file_path=p_paths["tables"] / fname,
        required_cols={"method", "depth", "mae_mean"},
        hint=f"Run compare_methods.py for profile '{profile}'.",
    )


def load_final_cost(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load and validate the profile's execution-cost table."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"]["final_cost"]
    return _load_validated_csv(
        cfg=cfg,
        profile=profile,
        file_path=p_paths["tables"] / fname,
        required_cols={
            "method",
            "noisy_executions_per_value",
            "classical_ideal_sims_per_value",
            "one_time_train_circuits",
        },
        hint=f"Run compare_methods.py for profile '{profile}'.",
    )


def load_final_ci(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load and validate the profile's bootstrap CI table."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"]["final_ci"]
    return _load_validated_csv(
        cfg=cfg,
        profile=profile,
        file_path=p_paths["tables"] / fname,
        required_cols={"method", "mae", "ci_low", "ci_high", "paired_vs_raw_diff_mean"},
        hint=f"Run compare_methods.py for profile '{profile}'.",
    )


def load_best_params(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load and validate the profile's selected ML hyperparameters JSON."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"]["best_params"]
    path = p_paths["tables"] / fname
    hint = f"Run train_models.py for profile '{profile}'."
    if not path.exists():
        return _missing_result(cfg, profile, path, hint)
    try:
        data = _cached_read_json(str(path), _file_mtime_ns(path), _ttl_bucket(cfg))
    except Exception as exc:
        return _missing_result(cfg, profile, path, hint, reason=str(exc))

    if data.get("profile") != profile:
        return _missing_result(
            cfg,
            profile,
            path,
            hint,
            reason=f"Profile mismatch in JSON: expected {profile!r}, got {data.get('profile')!r}.",
        )
    return LoadResult(ok=True, data=data, file_path=str(path))


def load_baseline_params(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load and validate the profile's selected baseline hyperparameters JSON."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"]["baseline_params"]
    path = p_paths["tables"] / fname
    hint = f"Run tune_baselines.py for profile '{profile}'."
    if not path.exists():
        return _missing_result(cfg, profile, path, hint)
    try:
        data = _cached_read_json(str(path), _file_mtime_ns(path), _ttl_bucket(cfg))
    except Exception as exc:
        return _missing_result(cfg, profile, path, hint, reason=str(exc))

    if data.get("profile") != profile:
        return _missing_result(
            cfg,
            profile,
            path,
            hint,
            reason=f"Profile mismatch in JSON: expected {profile!r}, got {data.get('profile')!r}.",
        )
    return LoadResult(ok=True, data=data, file_path=str(path))


def load_experiments_summary(cfg: dict[str, Any]) -> LoadResult:
    """Load the combined Stage-4 experiments summary JSON."""
    fname = cfg["dashboard"]["filenames"]["experiments_summary"]
    path = Path(cfg["paths"]["results"]) / "tables" / fname
    hint = "Run Prompt 4: scripts/run_experiments.py."
    if not path.exists():
        return _missing_result(cfg, cfg["active_noise_profile"], path, hint)
    try:
        data = _cached_read_json(str(path), _file_mtime_ns(path), _ttl_bucket(cfg))
    except Exception as exc:
        return _missing_result(cfg, cfg["active_noise_profile"], path, hint, reason=str(exc))
    return LoadResult(ok=True, data=data, file_path=str(path))


def load_experiment_table(
    cfg: dict[str, Any],
    profile: str,
    filename_key: str,
    required_cols: set[str],
) -> LoadResult:
    """Load a specific Stage-4 experiment CSV table for a given profile."""
    p_paths = profile_paths(cfg, profile)
    fname = cfg["dashboard"]["filenames"][filename_key]
    return _load_validated_csv(
        cfg=cfg,
        profile=profile,
        file_path=p_paths["tables"] / fname,
        required_cols=required_cols,
        hint="Run Prompt 4: scripts/run_experiments.py.",
        non_nan_cols=required_cols - {"sample_reasons"},
    )


def load_dataset_split(
    cfg: dict[str, Any],
    profile: str,
    split_name: str,
    sample_limit: int | None = None,
) -> LoadResult:
    """Load raw train/test CSV for a profile, optionally returning a seeded sample."""
    p_paths = profile_paths(cfg, profile)
    path = p_paths["raw"] / f"{profile}_{split_name}.csv"
    hint = f"Run generate_dataset.py --profile {profile} --splits {split_name}."
    res = _load_validated_csv(
        cfg=cfg,
        profile=profile,
        file_path=path,
        required_cols={"id", "split", "depth", "noisy_target", "ideal_target"},
        hint=hint,
        check_profile_col=True,
        check_clip=True,
    )
    if not res.ok:
        return res

    df: pd.DataFrame = res.data
    if sample_limit is not None and len(df) > sample_limit:
        rng = np.random.default_rng(int(cfg["project"]["seed"]))
        idx = np.sort(rng.choice(len(df), size=int(sample_limit), replace=False))
        df = df.iloc[idx].reset_index(drop=True)
    return LoadResult(ok=True, data=df, file_path=str(path))


def load_dataset_sample_combined(
    cfg: dict[str, Any],
    profile: str,
) -> LoadResult:
    """Load combined train+test dataset capped at dashboard.data.max_scatter_points."""
    train_res = load_dataset_split(cfg, profile, "train")
    if not train_res.ok:
        return train_res
    test_res = load_dataset_split(cfg, profile, "test")
    if not test_res.ok:
        return test_res

    combined = pd.concat([train_res.data, test_res.data], ignore_index=True)
    max_pts = int(cfg["dashboard"]["data"]["max_scatter_points"])
    if len(combined) > max_pts:
        rng = np.random.default_rng(int(cfg["project"]["seed"]))
        idx = np.sort(rng.choice(len(combined), size=max_pts, replace=False))
        combined = combined.iloc[idx].reset_index(drop=True)
    return LoadResult(ok=True, data=combined, file_path=train_res.file_path)


def load_model_strict(
    cfg: dict[str, Any],
    profile: str,
    model_path: Path | None = None,
) -> MitigationModel:
    """Load a MitigationModel strictly enforcing expected profile and observable."""
    p_paths = profile_paths(cfg, profile)
    target_path = model_path or (p_paths["models"] / cfg["dashboard"]["filenames"]["best_model"])
    if not target_path.exists():
        raise FileNotFoundError(f"Saved model not found: {target_path}")
    return _cached_load_model(
        str(target_path),
        _file_mtime_ns(target_path),
        profile,
        str(cfg["target_observable"]),
    )


def load_profile_model(cfg: dict[str, Any], profile: str) -> LoadResult:
    """Load the profile's saved best ML model bundle safely as a LoadResult."""
    p_paths = profile_paths(cfg, profile)
    model_path = p_paths["models"] / cfg["dashboard"]["filenames"]["best_model"]
    hint = f"Run train_models.py --profile {profile}."
    try:
        model = load_model_strict(cfg, profile, model_path=model_path)
    except Exception as exc:
        return _missing_result(cfg, profile, model_path, hint, reason=str(exc))
    return LoadResult(ok=True, data=model, file_path=str(model_path))


def system_status(cfg: dict[str, Any], profile: str) -> list[dict[str, Any]]:
    """Inspect all expected artifacts for ``profile`` for the About -> System check panel."""
    p_paths = profile_paths(cfg, profile)
    fnames = cfg["dashboard"]["filenames"]
    expected: list[tuple[str, Path]] = [
        ("Train CSV", p_paths["raw"] / f"{profile}_train.csv"),
        ("Test CSV", p_paths["raw"] / f"{profile}_test.csv"),
        ("ML best_params", p_paths["tables"] / fnames["best_params"]),
        ("ML best_model", p_paths["models"] / fnames["best_model"]),
        ("ML test_results", p_paths["tables"] / fnames["test_results"]),
        ("Baseline params", p_paths["tables"] / fnames["baseline_params"]),
        ("Final comparison", p_paths["tables"] / fnames["final_comparison"]),
        ("Final by depth", p_paths["tables"] / fnames["final_by_depth"]),
        ("Final cost", p_paths["tables"] / fnames["final_cost"]),
        ("Final CI", p_paths["tables"] / fnames["final_ci"]),
        (
            "Experiments summary",
            Path(cfg["paths"]["results"]) / "tables" / fnames["experiments_summary"],
        ),
    ]

    model_res = load_profile_model(cfg, profile)
    model_meta = model_res.data.metadata if model_res.ok else {}

    records: list[dict[str, Any]] = []
    for label, path in expected:
        exists = path.exists()
        rows_count = "-"
        mod_time = ""
        cfg_hash = ""
        d_hash = ""
        if exists:
            stat = path.stat()
            mod_time = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
            if path.suffix == ".csv":
                try:
                    df = _cached_read_csv(str(path), stat.st_mtime_ns, _ttl_bucket(cfg))
                    rows_count = str(int(len(df)))
                except Exception:
                    rows_count = "read_error"
            if label == "Train CSV":
                d_hash = compute_file_hash(path)[:12]
            if label == "ML best_model" and model_meta:
                cfg_hash = str(model_meta.get("config_hash", ""))[:12]
                d_hash = str(model_meta.get("data_hash", ""))[:12]

        records.append(
            {
                "artifact": label,
                "status": "FOUND" if exists else "MISSING",
                "rows": rows_count,
                "modified_utc": mod_time,
                "config_hash": cfg_hash,
                "data_hash": d_hash,
                "path": str(path),
            }
        )
    return records

