"""Unit and integration tests for Stage 2 ML error mitigation pipeline.

Why this module exists:
ML pipelines can silently fail through data leakage (ideal_* columns sneaking
into X), column-order sensitivity, broken joblib reloads, or accidentally
reading the test CSV during hyperparameter selection. These fast tests verify
every safety guard using tiny datasets.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import train_models
from src.config_loader import load_config, validate_config
from src.features import build_features
from src.models import (
    MitigationModel,
    build_model_metadata,
    build_pipeline,
    build_target,
    compute_config_hash,
    load_model,
    save_model,
)
from src.validation import assert_train_below_test_depth

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _make_tiny_frame(cfg: dict, depths: list[int], per_depth: int, seed: int) -> pd.DataFrame:
    """Build a small synthetic DataFrame matching the dataset CSV schema."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    idx = 0
    target_obs = cfg["target_observable"]
    for depth in depths:
        for _ in range(per_depth):
            row: dict = {
                "id": f"syn_{depth}_{idx}",
                "split": "train",
                "seed_circuit": int(rng.integers(1, 100000)),
                "depth": int(depth),
                "n_cx": int((cfg["circuit"]["n_qubits"] - 1) * depth),
                "n_1q_gates": int(2 * cfg["circuit"]["n_qubits"] * depth),
                "noise_profile": cfg["active_noise_profile"],
                "p1": 0.001,
                "p2": 0.01,
            }
            decay = float(np.exp(-0.08 * depth))
            for obs in cfg["observables"]:
                ideal_val = float(rng.uniform(-1.0, 1.0))
                noisy_val = float(np.clip(ideal_val * decay + rng.normal(0.0, 0.02), -1.0, 1.0))
                row[f"ideal_{obs}"] = ideal_val
                row[f"noisy_{obs}"] = noisy_val
            row["ideal_target"] = row[f"ideal_{target_obs}"]
            row["noisy_target"] = row[f"noisy_{target_obs}"]
            row["circuit_qasm"] = "OPENQASM 3.0;"
            rows.append(row)
            idx += 1
    return pd.DataFrame(rows)


def test_build_features_never_leaks_ideal_columns() -> None:
    """1. Leakage guard: build_features must never include any ideal_* column."""
    cfg = load_config(CONFIG_PATH)
    df = _make_tiny_frame(cfg, depths=[2, 4, 6], per_depth=3, seed=cfg["project"]["seed"])

    for fs in cfg["ml"]["feature_sets"]:
        X, feature_names = build_features(df, fs)
        assert not any(col.startswith("ideal_") for col in feature_names)
        assert not any(col.startswith("ideal_") for col in X.columns)
        assert "ideal_target" not in feature_names


def test_shuffled_dataframe_columns_give_identical_predictions() -> None:
    """2. Feature-order invariance: shuffling df columns gives identical predictions."""
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["seed"]
    df = _make_tiny_frame(cfg, depths=[2, 4, 6, 8], per_depth=4, seed=seed)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))

    for fs in cfg["ml"]["feature_sets"]:
        X, feature_names = build_features(df, fs)
        y = build_target(df, "residual")
        pipe = build_pipeline("ridge", seed=seed)
        pipe.fit(X, y)
        model = MitigationModel(
            pipeline=pipe,
            family="ridge",
            feature_set=fs,
            target_form="residual",
            feature_names=feature_names,
            clip=clip,
        )

        rng = np.random.default_rng(seed)
        shuffled_cols = list(df.columns)
        rng.shuffle(shuffled_cols)
        df_shuffled = df[shuffled_cols].copy()

        pred_orig = model.predict(df)
        pred_shuf = model.predict(df_shuffled)
        assert np.allclose(pred_orig, pred_shuf, atol=1e-12)


def test_predictions_stay_within_ml_clip() -> None:
    """3. Range test: all predictions must stay inside ml.clip even for extreme inputs."""
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["seed"]
    df = _make_tiny_frame(cfg, depths=[2, 4, 6], per_depth=4, seed=seed)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))

    X, feature_names = build_features(df, "F3")
    y = build_target(df, "direct")
    pipe = build_pipeline("ridge", seed=seed)
    pipe.fit(X, y)
    model = MitigationModel(
        pipeline=pipe,
        family="ridge",
        feature_set="F3",
        target_form="direct",
        feature_names=feature_names,
        clip=clip,
    )

    extreme_df = df.copy()
    extreme_df["noisy_target"] = 1.0
    extreme_df["depth"] = 500
    preds = model.predict(extreme_df)
    assert np.all(preds >= clip[0])
    assert np.all(preds <= clip[1])


def test_saved_model_reloads_and_predicts_identically(tmp_path: Path) -> None:
    """4. Reload test: joblib-saved model loads and predicts identically."""
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["seed"]
    profile = cfg["active_noise_profile"]
    df = _make_tiny_frame(cfg, depths=[2, 4, 6], per_depth=4, seed=seed)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))

    X, feature_names = build_features(df, "F2")
    y = build_target(df, "residual")
    pipe = build_pipeline("random_forest", seed=seed, params={"model__n_estimators": 20})
    pipe.fit(X, y)
    meta = build_model_metadata(
        cfg=cfg,
        profile_name=profile,
        train_depth_range=(2, 6),
        data_hash="dummyhash",
        seed=seed,
    )
    model = MitigationModel(
        pipeline=pipe,
        family="random_forest",
        feature_set="F2",
        target_form="residual",
        feature_names=feature_names,
        clip=clip,
        metadata=meta,
    )
    model_path = tmp_path / "model.pkl"
    save_model(model, model_path)

    reloaded = load_model(
        model_path,
        expected_profile=profile,
        expected_target_observable=cfg["target_observable"],
    )
    assert np.allclose(model.predict(df), reloaded.predict(df), atol=1e-12)


def test_determinism_same_seed_gives_identical_validation_mae(tmp_path: Path) -> None:
    """5. Determinism test: running train_models twice with same seed gives same val MAE."""
    base_cfg = copy.deepcopy(load_config(CONFIG_PATH))
    base_cfg["depth_split"]["train"] = {"min": 2, "max": 6, "circuits_per_depth": 5}
    base_cfg["ml"]["models"] = ["ridge", "random_forest"]
    base_cfg["ml"]["feature_sets"] = ["F1", "F2"]
    base_cfg["ml"]["target_forms"] = ["direct"]

    train_df = _make_tiny_frame(base_cfg, depths=[2, 3, 4, 5, 6], per_depth=5, seed=42)

    val_tables: list[pd.DataFrame] = []
    for run_name in ("run1", "run2"):
        run_dir = tmp_path / run_name
        raw_dir = run_dir / "raw"
        models_dir = run_dir / "models"
        results_dir = run_dir / "results"
        figures_dir = results_dir / "figures"
        raw_dir.mkdir(parents=True)

        train_df.to_csv(raw_dir / "default_train.csv", index=False)
        cfg_copy = copy.deepcopy(base_cfg)
        cfg_copy["paths"] = {
            "raw": str(raw_dir),
            "processed": str(run_dir / "processed"),
            "models": str(models_dir),
            "results": str(results_dir),
            "figures": str(figures_dir),
        }
        cfg_file = run_dir / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg_copy), encoding="utf-8")

        train_models.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
        val_tables.append(pd.read_csv(results_dir / "tables" / "default" / "validation_scores.csv"))

    assert np.allclose(
        val_tables[0]["val_mae"].to_numpy(),
        val_tables[1]["val_mae"].to_numpy(),
        atol=1e-12,
    )


def test_config_hash_changes_on_relevant_change() -> None:
    """6. Config hash must change when ML, circuit, noise, or observable config changes."""
    cfg_a = copy.deepcopy(load_config(CONFIG_PATH))
    cfg_b = copy.deepcopy(cfg_a)
    cfg_b["ml"]["search"]["n_iter"] = 99

    cfg_c = copy.deepcopy(cfg_a)
    cfg_c["noise_profiles"]["default"]["p2"] = 0.05

    assert compute_config_hash(cfg_a) != compute_config_hash(cfg_b)
    assert compute_config_hash(cfg_a) != compute_config_hash(cfg_c)


def test_depth_overlap_guard_raises() -> None:
    """7. Depth overlap guard raises when train max depth >= test min depth."""
    with pytest.raises(ValueError):
        assert_train_below_test_depth(train_max_depth=8, test_depths=[8, 10, 12])
    with pytest.raises(ValueError):
        assert_train_below_test_depth(train_max_depth=10, test_depths=[9, 11])
    assert_train_below_test_depth(train_max_depth=8, test_depths=[10, 12])


def test_profile_mismatch_guard_raises(tmp_path: Path) -> None:
    """8. Profile mismatch guard raises unless allow_profile_mismatch=True."""
    cfg = load_config(CONFIG_PATH)
    seed = cfg["project"]["seed"]
    df = _make_tiny_frame(cfg, depths=[2, 4], per_depth=3, seed=seed)
    X, feature_names = build_features(df, "F1")
    pipe = build_pipeline("ridge", seed=seed)
    pipe.fit(X, build_target(df, "direct"))

    meta = build_model_metadata(
        cfg=cfg,
        profile_name="default",
        train_depth_range=(2, 4),
        data_hash="abc",
        seed=seed,
    )
    model = MitigationModel(
        pipeline=pipe,
        family="ridge",
        feature_set="F1",
        target_form="direct",
        feature_names=feature_names,
        clip=(-1.0, 1.0),
        metadata=meta,
    )
    path = tmp_path / "default_model.pkl"
    save_model(model, path)

    with pytest.raises(ValueError):
        load_model(path, expected_profile="high")

    # Explicit override allowed for cross-noise experiments.
    loaded = load_model(path, expected_profile="high", allow_profile_mismatch=True)
    assert loaded.metadata["noise_profile"] == "default"


def test_train_models_never_opens_test_csv(tmp_path: Path) -> None:
    """9. train_models.py must succeed when test CSV does not exist at all."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["depth_split"]["train"] = {"min": 2, "max": 6, "circuits_per_depth": 4}
    cfg["ml"]["models"] = ["ridge"]
    cfg["ml"]["feature_sets"] = ["F1"]
    cfg["ml"]["target_forms"] = ["direct", "residual"]

    raw_dir = tmp_path / "raw"
    models_dir = tmp_path / "models"
    results_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)

    train_df = _make_tiny_frame(cfg, depths=[2, 3, 4, 5, 6], per_depth=4, seed=42)
    train_df.to_csv(raw_dir / "default_train.csv", index=False)
    # Deliberately ensure default_test.csv is absent.
    assert not (raw_dir / "default_test.csv").exists()

    cfg["paths"] = {
        "raw": str(raw_dir),
        "processed": str(tmp_path / "processed"),
        "models": str(models_dir),
        "results": str(results_dir),
        "figures": str(results_dir / "figures"),
    }
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    train_models.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
    best_params_file = results_dir / "tables" / "default" / "best_params.json"
    assert best_params_file.exists()
    data = json.loads(best_params_file.read_text(encoding="utf-8"))
    assert "overall_winner" in data


def test_ml_config_validation_catches_invalid_values() -> None:
    """Verify validate_config rejects unknown models, empty lists, and bad holdout."""
    base = load_config(CONFIG_PATH)

    bad_model = copy.deepcopy(base)
    bad_model["ml"]["models"] = ["xgboost"]
    with pytest.raises(ValueError, match="Unknown model"):
        validate_config(bad_model)

    empty_fs = copy.deepcopy(base)
    empty_fs["ml"]["feature_sets"] = []
    with pytest.raises(ValueError, match="non-empty"):
        validate_config(empty_fs)

    bad_holdout = copy.deepcopy(base)
    n_train_depths = (
        bad_holdout["depth_split"]["train"]["max"]
        - bad_holdout["depth_split"]["train"]["min"]
        + 1
    )
    bad_holdout["ml"]["validation"]["holdout_top_depths"] = n_train_depths
    with pytest.raises(ValueError, match="holdout_top_depths"):
        validate_config(bad_holdout)

