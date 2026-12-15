"""Smoke tests for P13: Machine-Learning Error Mitigation dataset pipeline.

Why this module exists:
Quantum simulation bugs—such as reversed qubit ordering, non-reproducible RNG
streams, or broken noise models—can silently corrupt an entire 5,000-row dataset.
These fast tests verify core physics, config validation, and reproducibility.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit

from src.circuits import random_circuit
from src.config_loader import expected_row_count, load_config, validate_config
from src.dataset import build_dataset
from src.noise import build_noise_model
from src.observables import parse_observable
from src.simulate import (
    build_density_matrix_simulator,
    expval_from_rho,
    ideal_expval,
    noisy_density_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _small_config() -> dict:
    """Load the project config and shrink depth counts for fast unit tests."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    for split_name in ("train", "test"):
        cfg["depth_split"][split_name]["circuits_per_depth"] = 2
    return cfg


def test_observable_ordering_acts_on_correct_qubit() -> None:
    """Verify Qiskit right-to-left Pauli ordering: 'Z0' must measure qubit 0.

    Why: Qiskit orders Pauli strings little-endian (rightmost character = qubit 0).
    Flipping qubit 0 to |1> while leaving other qubits in |0> must yield <Z0> = -1
    and <Z1> = +1.
    """
    cfg = load_config(CONFIG_PATH)
    n_qubits = cfg["circuit"]["n_qubits"]

    qc = QuantumCircuit(n_qubits)
    qc.x(0)  # Put qubit 0 in |1>, leaving qubits 1..n-1 in |0>.

    z0 = parse_observable("Z0", n_qubits)
    z1 = parse_observable("Z1", n_qubits)
    z0z1 = parse_observable("Z0Z1", n_qubits)

    assert ideal_expval(qc, z0) == pytest.approx(-1.0, abs=1e-9)
    assert ideal_expval(qc, z1) == pytest.approx(1.0, abs=1e-9)
    assert ideal_expval(qc, z0z1) == pytest.approx(-1.0, abs=1e-9)


def test_zero_noise_matches_ideal_expval() -> None:
    """Verify noisy simulation with p1=0, p2=0 equals ideal Statevector within 1e-6.

    Why: When depolarizing probabilities are zero, the density-matrix simulator
    must evolve the state unitarily and match the noiseless Statevector exactly.
    """
    cfg = load_config(CONFIG_PATH)
    n_qubits = cfg["circuit"]["n_qubits"]
    depth = cfg["depth_split"]["train"]["min"]
    rng = np.random.default_rng(cfg["project"]["seed"])

    circuit = random_circuit(n_qubits=n_qubits, depth=depth, rng=rng)
    zero_noise = build_noise_model(p1=0.0, p2=0.0)
    simulator = build_density_matrix_simulator(zero_noise)
    rho = noisy_density_matrix(circuit, simulator)

    for obs_name in cfg["observables"]:
        op = parse_observable(obs_name, n_qubits)
        ideal = ideal_expval(circuit, op)
        noisy = expval_from_rho(rho, op)
        assert noisy == pytest.approx(ideal, abs=1e-6)


def test_expectation_values_within_physical_range() -> None:
    """Verify every noisy_* and ideal_* value in a small dataset lies in [-1, 1].

    Why: Pauli Z-product observables have eigenvalues +/-1, so any expectation
    value outside [-1, 1] indicates a simulation or normalization bug.
    """
    cfg = _small_config()
    profile = cfg["active_noise_profile"]
    tol = float(cfg["runtime"]["range_tolerance"])

    df = build_dataset(cfg=cfg, split_name="train", profile_name=profile)
    expval_cols = [
        col for col in df.columns if col.startswith("noisy_") or col.startswith("ideal_")
    ]
    assert not df[expval_cols].isna().any().any()
    assert (df[expval_cols].min().min() >= -1.0 - tol)
    assert (df[expval_cols].max().max() <= 1.0 + tol)


def test_reproducibility_same_seed_gives_identical_dataset() -> None:
    """Verify building a small dataset twice with the same seed gives identical data.

    Why: ML error-mitigation benchmarks must be deterministic across runs so
    dataset splits and model evaluations remain comparable.
    """
    cfg_a = _small_config()
    cfg_b = _small_config()
    profile = cfg_a["active_noise_profile"]

    df_a = build_dataset(cfg=cfg_a, split_name="train", profile_name=profile)
    df_b = build_dataset(cfg=cfg_b, split_name="train", profile_name=profile)

    assert df_a.equals(df_b)


def test_row_counts_match_config_computation() -> None:
    """Verify generated rows equal (max - min + 1) * circuits_per_depth for each split.

    Why: Dataset size must be driven purely by config.yaml without hardcoding.
    """
    cfg = _small_config()
    profile = cfg["active_noise_profile"]

    train_df = build_dataset(cfg=cfg, split_name="train", profile_name=profile)
    test_df = build_dataset(cfg=cfg, split_name="test", profile_name=profile)

    assert len(train_df) == expected_row_count(cfg, "train")
    assert len(test_df) == expected_row_count(cfg, "test")
    # Ensure train and test IDs never collide across splits.
    assert set(train_df["id"]).isdisjoint(set(test_df["id"]))


def test_config_validation_rejects_invalid_settings() -> None:
    """Verify config_loader catches invalid observable, qubit, and split settings."""
    base_cfg = load_config(CONFIG_PATH)

    bad_target = copy.deepcopy(base_cfg)
    bad_target["target_observable"] = "Z99"
    with pytest.raises(ValueError):
        validate_config(bad_target)

    bad_qubit = copy.deepcopy(base_cfg)
    bad_qubit["observables"].append(f"Z{base_cfg['circuit']['n_qubits']}")
    with pytest.raises(ValueError):
        validate_config(bad_qubit)

    bad_depth = copy.deepcopy(base_cfg)
    bad_depth["depth_split"]["train"]["min"] = 10
    bad_depth["depth_split"]["train"]["max"] = 2
    with pytest.raises(ValueError):
        validate_config(bad_depth)

    bad_cpd = copy.deepcopy(base_cfg)
    bad_cpd["depth_split"]["test"]["circuits_per_depth"] = 0
    with pytest.raises(ValueError):
        validate_config(bad_cpd)

