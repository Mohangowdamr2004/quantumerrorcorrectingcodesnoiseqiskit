"""Unit and integration tests for Stage 4 realistic noise, profile scoping, and experiments.

Why this module exists:
Verifies backward compatibility with the Prompt-1 default dataset, mathematical
correctness of readout confusion matrices and multinomial shot sampling,
reproducibility of per-qubit noise spread, profile isolation via profile_paths,
and strict anti-leakage rules in experiments.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from qiskit import QuantumCircuit

from scripts import run_experiments
from src.circuits import random_circuit
from src.config_loader import load_config, validate_config
from src.dataset import build_dataset
from src.executors import noisy_executor, qasm_to_circuit
from src.models import load_model
from src.noise import build_noise_model_from_profile, build_readout_matrices
from src.observables import parse_observable
from src.simulate import (
    build_density_matrix_simulator,
    expval_from_rho,
    noisy_density_matrix,
    noisy_expectations,
)
from src.utils import profile_paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def test_default_profile_regression_matches_saved_csv() -> None:
    """1. Regenerating first few default rows must match existing default_train.csv within 1e-9."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["depth_split"]["train"]["max"] = cfg["depth_split"]["train"]["min"]
    cfg["depth_split"]["train"]["circuits_per_depth"] = 3

    regen_df = build_dataset(cfg=cfg, split_name="train", profile_name="default")
    saved_df = pd.read_csv(Path(cfg["paths"]["raw"]) / "default_train.csv", nrows=3)

    assert regen_df["seed_circuit"].tolist() == saved_df["seed_circuit"].tolist()
    assert regen_df["circuit_qasm"].tolist() == saved_df["circuit_qasm"].tolist()
    for obs in cfg["observables"]:
        assert np.allclose(
            regen_df[f"noisy_{obs}"].to_numpy(),
            saved_df[f"noisy_{obs}"].to_numpy(),
            atol=1.0e-9,
        )
        assert np.allclose(
            regen_df[f"ideal_{obs}"].to_numpy(),
            saved_df[f"ideal_{obs}"].to_numpy(),
            atol=1.0e-9,
        )


def test_pipeline_without_readout_or_shots_matches_rho_expectation() -> None:
    """2. With readout and shots off, noisy_expectations matches rho.expectation_value within 1e-9."""
    cfg = load_config(CONFIG_PATH)
    n_qubits = int(cfg["circuit"]["n_qubits"])
    profile = cfg["noise_profiles"]["default"]
    qc = random_circuit(
        n_qubits=n_qubits,
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    nm = build_noise_model_from_profile(profile, n_qubits, cfg["project"]["seed"])
    sim = build_density_matrix_simulator(nm)
    rho = noisy_density_matrix(qc, sim)

    pipe_vals = noisy_expectations(
        circuit=qc,
        simulator=sim,
        obs_names=cfg["observables"],
        n_qubits=n_qubits,
        profile_cfg=profile,
        readout_matrices=None,
    )
    for obs in cfg["observables"]:
        op = parse_observable(obs, n_qubits)
        rho_val = expval_from_rho(rho, op)
        assert abs(pipe_vals[obs] - rho_val) <= 1.0e-9


def test_readout_zero_matches_exact_and_nonzero_changes_values() -> None:
    """3. Readout with p01=p10=0 equals exact; p > 0 changes expectation values."""
    cfg = load_config(CONFIG_PATH)
    n_qubits = int(cfg["circuit"]["n_qubits"])
    qc = random_circuit(
        n_qubits=n_qubits,
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    base_profile = copy.deepcopy(cfg["noise_profiles"]["default"])
    nm = build_noise_model_from_profile(base_profile, n_qubits, cfg["project"]["seed"])
    sim = build_density_matrix_simulator(nm)

    exact_vals = noisy_expectations(
        qc, sim, cfg["observables"], n_qubits, base_profile, readout_matrices=None
    )

    zero_ro_prof = copy.deepcopy(base_profile)
    zero_ro_prof["readout"] = {"p01": 0.0, "p10": 0.0}
    ro_zero = build_readout_matrices(zero_ro_prof, n_qubits, cfg["project"]["seed"])
    zero_ro_vals = noisy_expectations(
        qc, sim, cfg["observables"], n_qubits, zero_ro_prof, readout_matrices=ro_zero
    )
    for obs in cfg["observables"]:
        assert abs(zero_ro_vals[obs] - exact_vals[obs]) <= 1.0e-12

    nonzero_ro_prof = copy.deepcopy(base_profile)
    nonzero_ro_prof["readout"] = {"p01": 0.03, "p10": 0.05}
    ro_nonzero = build_readout_matrices(nonzero_ro_prof, n_qubits, cfg["project"]["seed"])
    nonzero_vals = noisy_expectations(
        qc, sim, cfg["observables"], n_qubits, nonzero_ro_prof, readout_matrices=ro_nonzero
    )
    assert any(abs(nonzero_vals[obs] - exact_vals[obs]) > 1.0e-3 for obs in cfg["observables"])


def test_shot_sampling_reproducible_and_converges_at_1m_shots() -> None:
    """4. Multinomial shot sampling is reproducible and matches exact within 3e-3 at 1M shots."""
    cfg = load_config(CONFIG_PATH)
    n_qubits = int(cfg["circuit"]["n_qubits"])
    qc = random_circuit(
        n_qubits=n_qubits,
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    exact_prof = copy.deepcopy(cfg["noise_profiles"]["default"])
    nm = build_noise_model_from_profile(exact_prof, n_qubits, cfg["project"]["seed"])
    sim = build_density_matrix_simulator(nm)
    exact_vals = noisy_expectations(qc, sim, cfg["observables"], n_qubits, exact_prof)

    shot_prof = copy.deepcopy(exact_prof)
    shot_prof["shots"] = 1_000_000
    s1 = noisy_expectations(
        qc, sim, cfg["observables"], n_qubits, shot_prof, shot_seed=12345
    )
    s2 = noisy_expectations(
        qc, sim, cfg["observables"], n_qubits, shot_prof, shot_seed=12345
    )
    for obs in cfg["observables"]:
        assert s1[obs] == s2[obs]
        assert abs(s1[obs] - exact_vals[obs]) <= 3.0e-3


def test_realistic_profile_bounds_and_per_qubit_reproducibility() -> None:
    """5. Realistic profile stays in [-1, 1], differs from ideal, and spread is reproducible."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["depth_split"]["train"]["max"] = cfg["depth_split"]["train"]["min"]
    cfg["depth_split"]["train"]["circuits_per_depth"] = 2

    df_a = build_dataset(cfg, split_name="train", profile_name="realistic")
    df_b = build_dataset(cfg, split_name="train", profile_name="realistic")
    assert df_a.equals(df_b)

    exp_cols = [c for c in df_a.columns if c.startswith("noisy_") or c.startswith("ideal_")]
    assert (df_a[exp_cols].min().min() >= -1.0 - 1e-9)
    assert (df_a[exp_cols].max().max() <= 1.0 + 1e-9)
    assert not np.allclose(df_a["noisy_target"], df_a["ideal_target"])


def test_executor_matches_dataset_noisy_value_for_realistic() -> None:
    """6. Prompt-3 noisy_executor and dataset builder produce identical noisy values."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["depth_split"]["train"]["max"] = cfg["depth_split"]["train"]["min"]
    cfg["depth_split"]["train"]["circuits_per_depth"] = 2

    df = build_dataset(cfg, split_name="train", profile_name="realistic")
    exec_fn = noisy_executor(cfg, profile_name="realistic")

    for _, row in df.iterrows():
        qc = qasm_to_circuit(row["circuit_qasm"])
        assert abs(exec_fn(qc) - float(row["noisy_target"])) <= 1.0e-9


def test_profile_paths_are_isolated() -> None:
    """7. profile_paths must keep models, tables, figures, and processed dirs disjoint."""
    cfg = load_config(CONFIG_PATH)
    p_def = profile_paths(cfg, "default")
    p_real = profile_paths(cfg, "realistic")

    for key in ("processed", "models", "tables", "figures"):
        assert p_def[key] != p_real[key]
        assert p_def[key].name == "default"
        assert p_real[key].name == "realistic"


def test_load_model_profile_mismatch_guard(tmp_path: Path) -> None:
    """8. Loading a model with wrong expected_profile raises unless allow_profile_mismatch=True."""
    cfg = load_config(CONFIG_PATH)
    best_pkl = profile_paths(cfg, "default")["models"] / "best_model.pkl"
    if not best_pkl.exists():
        pytest.skip("default/best_model.pkl not present")

    with pytest.raises(ValueError, match="Noise profile mismatch"):
        load_model(best_pkl, expected_profile="realistic")

    loaded = load_model(best_pkl, expected_profile="realistic", allow_profile_mismatch=True)
    assert loaded.metadata["noise_profile"] == "default"


def test_experiments_never_use_test_labels_for_selection(tmp_path: Path) -> None:
    """9. Shuffling test labels must not alter fixed hyperparameters or training fit in E2."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["experiments"]["profiles_for_size_and_depth"] = ["default"]
    cfg["experiments"]["fast"]["fractions"] = [0.5]
    cfg["experiments"]["fast"]["repeats"] = 1

    base_raw = Path(cfg["paths"]["raw"])
    base_tables = profile_paths(cfg, "default")["tables"]
    train_df = pd.read_csv(base_raw / "default_train.csv").head(40)
    test_df = pd.read_csv(base_raw / "default_test.csv").head(40)
    bp = json.loads((base_tables / "best_params.json").read_text(encoding="utf-8"))

    # Shuffle test labels in run B and verify the fitted model parameters/predictions on X_test are identical.
    preds_by_run: list[np.ndarray] = []
    for run_name, shuffle_labels in (("orig", False), ("shuffled", True)):
        r_dir = tmp_path / run_name
        (r_dir / "raw").mkdir(parents=True)
        (r_dir / "results" / "tables" / "default").mkdir(parents=True)
        (r_dir / "results" / "figures").mkdir(parents=True)

        train_df.to_csv(r_dir / "raw" / "default_train.csv", index=False)
        t_df = test_df.copy()
        if shuffle_labels:
            rng = np.random.default_rng(999)
            t_df["ideal_target"] = rng.permutation(t_df["ideal_target"].to_numpy())
        t_df.to_csv(r_dir / "raw" / "default_test.csv", index=False)
        (r_dir / "results" / "tables" / "default" / "best_params.json").write_text(
            json.dumps(bp), encoding="utf-8"
        )

        cfg_r = copy.deepcopy(cfg)
        cfg_r["paths"] = {
            "raw": str(r_dir / "raw"),
            "processed": str(r_dir / "processed"),
            "models": str(r_dir / "models"),
            "results": str(r_dir / "results"),
            "figures": str(r_dir / "results" / "figures"),
        }
        e2_df, _ = run_experiments.run_e2_training_size(cfg_r, ["default"], fast=True)
        assert e2_df["winner_combo"].iloc[0] == bp["overall_winner"]["combo"]

        # Direct check: refit winner with same inputs produces identical predictions on unshuffled features.
        model = run_experiments._fit_fixed_winner(
            train_df, bp["overall_winner"], seed=cfg["ml"]["seeds"][0], clip=(-1.0, 1.0)
        )
        preds_by_run.append(model.predict(test_df))

    assert np.allclose(preds_by_run[0], preds_by_run[1], atol=1e-12)


def test_stage4_config_validation_errors() -> None:
    """10. Config validation rejects t2 > 2*t1, negative probabilities, and shots = 0."""
    base = load_config(CONFIG_PATH)

    bad_t2 = copy.deepcopy(base)
    bad_t2["noise_profiles"]["realistic"]["thermal_relaxation"]["t2_us"] = 250
    with pytest.raises(ValueError, match="t2_us"):
        validate_config(bad_t2)

    bad_prob = copy.deepcopy(base)
    bad_prob["noise_profiles"]["realistic"]["readout"]["p01"] = -0.01
    with pytest.raises(ValueError, match="p01"):
        validate_config(bad_prob)

    bad_shots = copy.deepcopy(base)
    bad_shots["noise_profiles"]["default_shots100"]["shots"] = 0
    with pytest.raises(ValueError, match="shots"):
        validate_config(bad_shots)

