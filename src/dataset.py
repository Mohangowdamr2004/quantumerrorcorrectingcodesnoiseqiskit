"""Dataset builder generating paired ideal and noisy expectation values.

Why this module exists:
ML error mitigation learns a mapping from noisy circuit observables (and
structural circuit metadata like depth and gate counts) to ideal expectation
values. Generating all circuits deterministically from config and SeedSequence
guarantees train/test separation and exact reproducibility.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from qiskit.qasm3 import dumps as qasm3_dumps
from qiskit.quantum_info import Statevector
from tqdm import tqdm

from src.circuits import random_circuit
from src.config_loader import expected_row_count
from src.noise import build_noise_model_from_profile, build_readout_matrices
from src.observables import parse_observable
from src.simulate import (
    build_density_matrix_simulator,
    noisy_expectations,
    z_observable_eigenvalues,
)
from src.utils import setup_logging


def _split_seed_sequence(cfg: dict[str, Any], split_name: str) -> np.random.SeedSequence:
    """Derive a deterministic child SeedSequence for a specific split.

    Why: Indexing into a fixed sorted list of split names ensures that generating
    only 'test' produces the exact same circuits as generating 'train' and 'test'
    together, while guaranteeing train and test never share RNG streams.
    """
    all_splits = sorted(cfg["depth_split"].keys())
    if split_name not in all_splits:
        raise ValueError(f"Unknown split {split_name!r}; expected one of {all_splits}.")

    root_ss = np.random.SeedSequence(cfg["project"]["seed"])
    split_children = root_ss.spawn(len(all_splits))
    return split_children[all_splits.index(split_name)]


def build_dataset(
    cfg: dict[str, Any],
    split_name: str,
    profile_name: str,
) -> pd.DataFrame:
    """Simulate all circuits for a split and noise profile and return a DataFrame.

    Why:
    - Each circuit is simulated once noiselessly (Statevector) and once with noise
      (Aer density_matrix), then evaluated across all configured observables.
    - Storing QASM3 strings alongside seed_circuit lets any individual sample be
      inspected or re-simulated later in Mitiq/Qiskit baselines.
    """
    logger = setup_logging()

    if profile_name not in cfg["noise_profiles"]:
        raise ValueError(
            f"Unknown noise profile {profile_name!r}. Available: "
            f"{list(cfg['noise_profiles'].keys())}"
        )

    circuit_cfg = cfg["circuit"]
    if circuit_cfg["gate_set"] != "ry_rz_cx" or circuit_cfg["entangler"] != "chain":
        raise ValueError(
            "Only gate_set='ry_rz_cx' and entangler='chain' are supported in this "
            f"version, got gate_set={circuit_cfg['gate_set']!r}, "
            f"entangler={circuit_cfg['entangler']!r}."
        )

    n_qubits = circuit_cfg["n_qubits"]
    split_cfg = cfg["depth_split"][split_name]
    d_min = split_cfg["min"]
    d_max = split_cfg["max"]
    circuits_per_depth = split_cfg["circuits_per_depth"]
    total_circuits = expected_row_count(cfg, split_name)

    profile = cfg["noise_profiles"][profile_name]
    p1 = float(profile["p1"])
    p2 = float(profile["p2"])
    project_seed = int(cfg["project"]["seed"])

    noise_model = build_noise_model_from_profile(
        profile_cfg=profile,
        n_qubits=n_qubits,
        project_seed=project_seed,
    )
    readout_matrices = build_readout_matrices(
        profile_cfg=profile,
        n_qubits=n_qubits,
        project_seed=project_seed,
    )
    simulator = build_density_matrix_simulator(noise_model)

    obs_names: list[str] = cfg["observables"]
    obs_ops = {name: parse_observable(name, n_qubits) for name in obs_names}
    eig_cache = {name: z_observable_eigenvalues(name, n_qubits) for name in obs_names}
    target_obs: str = cfg["target_observable"]

    # Clifford-only circuits apply only to the training split when enabled.
    use_clifford = bool(cfg["clifford_training"]["enabled"]) and split_name == "train"

    split_ss = _split_seed_sequence(cfg, split_name)
    circuit_seed_sequences = split_ss.spawn(total_circuits)

    eta_threshold = int(cfg["runtime"]["eta_after_circuits"])
    start_time = time.perf_counter()
    eta_logged = False

    rows: list[dict[str, Any]] = []
    circuit_idx = 0

    with tqdm(total=total_circuits, desc=f"{profile_name}/{split_name}", unit="circuit") as pbar:
        for depth in range(d_min, d_max + 1):
            for _ in range(circuits_per_depth):
                child_ss = circuit_seed_sequences[circuit_idx]
                # Draw an explicit 32-bit integer seed so it can be stored in CSV
                # and used later to reproduce the exact same circuit in isolation.
                seed_circuit = int(child_ss.generate_state(1, dtype=np.uint32)[0])
                rng = np.random.default_rng(seed_circuit)

                circuit = random_circuit(
                    n_qubits=n_qubits,
                    depth=depth,
                    rng=rng,
                    clifford=use_clifford,
                )

                # Count 1-qubit and 2-qubit gates from the actual circuit instructions.
                n_1q_gates = sum(1 for inst in circuit.data if len(inst.qubits) == 1)
                n_cx = sum(1 for inst in circuit.data if len(inst.qubits) == 2)

                # Compute all ideal observables from one Statevector pass.
                ideal_state = Statevector.from_instruction(circuit)
                # Compute all noisy observables through the shared pipeline.
                noisy_vals = noisy_expectations(
                    circuit=circuit,
                    simulator=simulator,
                    obs_names=obs_names,
                    n_qubits=n_qubits,
                    profile_cfg=profile,
                    shot_seed=seed_circuit,
                    readout_matrices=readout_matrices,
                    eigenvalue_cache=eig_cache,
                )

                row: dict[str, Any] = {
                    "id": f"{profile_name}_{split_name}_{circuit_idx:05d}",
                    "split": split_name,
                    "seed_circuit": seed_circuit,
                    "depth": depth,
                    "n_cx": n_cx,
                    "n_1q_gates": n_1q_gates,
                    "noise_profile": profile_name,
                    "p1": p1,
                    "p2": p2,
                }

                for obs_name in obs_names:
                    op = obs_ops[obs_name]
                    row[f"noisy_{obs_name}"] = noisy_vals[obs_name]
                    row[f"ideal_{obs_name}"] = float(ideal_state.expectation_value(op).real)

                row["noisy_target"] = row[f"noisy_{target_obs}"]
                row["ideal_target"] = row[f"ideal_{target_obs}"]
                row["circuit_qasm"] = qasm3_dumps(circuit)

                rows.append(row)
                circuit_idx += 1
                pbar.update(1)

                if (
                    not eta_logged
                    and circuit_idx == eta_threshold
                    and total_circuits > eta_threshold
                ):
                    elapsed = time.perf_counter() - start_time
                    estimated_total = elapsed * (total_circuits / eta_threshold)
                    remaining = max(0.0, estimated_total - elapsed)
                    logger.info(
                        "[%s/%s] After %d circuits (%.2fs): estimated remaining ~%.1fs "
                        "(total ~%.1fs).",
                        profile_name,
                        split_name,
                        eta_threshold,
                        elapsed,
                        remaining,
                        estimated_total,
                    )
                    eta_logged = True

    return pd.DataFrame(rows)

