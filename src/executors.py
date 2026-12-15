"""Quantum circuit executors and QASM3 reconstruction helpers for Mitiq baselines.

Why this module exists:
Mitiq error-mitigation functions (ZNE and CDR) expect an executor callable
that takes a quantum circuit and returns a scalar expectation value. Routing
noisy executors through the exact same ``noisy_expectations`` pipeline as
dataset.py guarantees that datasets, ZNE, CDR, and ML all experience identical
gate noise, readout errors, and shot sampling.
"""

from typing import Any, Callable, Union

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.qasm3 import loads as qasm3_loads

from src.noise import build_noise_model_from_profile, build_readout_matrices
from src.observables import parse_observable
from src.simulate import (
    build_density_matrix_simulator,
    ideal_expval,
    noisy_expectations,
    z_observable_eigenvalues,
)

# Gates explicitly covered by our noise models. Any other gate would run
# without noise and silently corrupt ZNE/CDR results.
SUPPORTED_NOISE_GATES = frozenset({"ry", "rz", "cx"})
_NON_GATE_OPS = frozenset({"barrier", "save_density_matrix"})


def qasm_to_circuit(qasm_str: str) -> QuantumCircuit:
    """Reconstruct a Qiskit QuantumCircuit from an OpenQASM 3 string.

    Why: Storing circuits as QASM3 strings in the CSV lets Stage 3/4 baselines
    run on the exact same circuits generated in Stage 1 without re-running RNGs.
    """
    return qasm3_loads(qasm_str)


def assert_supported_gates(circuit: QuantumCircuit) -> None:
    """Fail loudly if a circuit contains any gate not covered by the noise model.

    Why: Mitiq converts Qiskit -> Cirq -> Qiskit during folding and Clifford
    replacement. If that conversion ever introduces gates like 'u3', 'rx', or
    'h', our noise model (defined on ry, rz, cx only) would skip noise on them.
    """
    present_ops = set(circuit.count_ops().keys()) - _NON_GATE_OPS
    unsupported = sorted(present_ops - SUPPORTED_NOISE_GATES)
    if unsupported:
        raise ValueError(
            f"Circuit contains gates {unsupported} not covered by the noise model "
            f"{sorted(SUPPORTED_NOISE_GATES)}."
        )


def verify_qasm_roundtrip(train_df: pd.DataFrame, cfg: dict[str, Any]) -> int:
    """Verify that QASM3-reconstructed circuits match saved ideal_target values.

    Why: Confirms on the first ``qasm_check_rows`` rows of the training CSV that
    QASM3 serialization/deserialization preserved qubit ordering and angles
    within 1e-6 before running any baseline experiments.
    """
    n_rows = min(int(cfg["baselines"]["qasm_check_rows"]), len(train_df))
    n_qubits = int(cfg["circuit"]["n_qubits"])
    target_op = parse_observable(cfg["target_observable"], n_qubits)

    for idx in range(n_rows):
        row = train_df.iloc[idx]
        qc = qasm_to_circuit(row["circuit_qasm"])
        assert_supported_gates(qc)
        rebuilt_ideal = ideal_expval(qc, target_op)
        saved_ideal = float(row["ideal_target"])
        if abs(rebuilt_ideal - saved_ideal) > 1.0e-6:
            raise ValueError(
                f"QASM3 round-trip mismatch at row {idx} (id={row.get('id')}): "
                f"rebuilt={rebuilt_ideal:.9f} vs saved={saved_ideal:.9f}."
            )
    return n_rows


class CountingExecutor:
    """Callable wrapper around an expectation-value function that counts calls.

    Why: Mitiq treats executors as black-box functions. Counting every call
    measures the true circuit-execution overhead (shot/runtime cost) of ZNE and
    CDR compared to a single raw measurement or ML inference.
    """

    def __init__(self, fn: Callable[[QuantumCircuit], float]) -> None:
        self._fn = fn
        self.count: int = 0

    def __call__(self, circuit: QuantumCircuit) -> float:
        self.count += 1
        return float(self._fn(circuit))

    def reset(self) -> None:
        """Reset execution counter to zero."""
        self.count = 0


def noisy_executor(
    cfg: dict[str, Any],
    profile_name: Union[str, None] = None,
    shot_seed: Union[int, None] = None,
) -> CountingExecutor:
    """Build a counting noisy executor for the configured profile and observable.

    Why: Constructs its own AerSimulator and readout confusion matrices locally
    inside each worker process and delegates to ``noisy_expectations`` so that
    ZNE, CDR, and dataset generation see identical noise.
    """
    profile_key = profile_name or cfg["active_noise_profile"]
    if profile_key not in cfg["noise_profiles"]:
        raise ValueError(f"Unknown noise profile {profile_key!r}.")

    profile = cfg["noise_profiles"][profile_key]
    n_qubits = int(cfg["circuit"]["n_qubits"])
    project_seed = int(cfg["project"]["seed"])
    target_obs = cfg["target_observable"]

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
    eig_cache = {target_obs: z_observable_eigenvalues(target_obs, n_qubits)}
    call_counter = [0]

    def _run(circuit: QuantumCircuit) -> float:
        assert_supported_gates(circuit)
        call_counter[0] += 1
        effective_shot_seed = (
            int(shot_seed)
            if shot_seed is not None
            else int(
                np.random.SeedSequence([project_seed, call_counter[0]]).generate_state(
                    1, dtype=np.uint32
                )[0]
            )
        )
        vals = noisy_expectations(
            circuit=circuit,
            simulator=simulator,
            obs_names=[target_obs],
            n_qubits=n_qubits,
            profile_cfg=profile,
            shot_seed=effective_shot_seed,
            readout_matrices=readout_matrices,
            eigenvalue_cache=eig_cache,
        )
        return vals[target_obs]

    return CountingExecutor(_run)


def ideal_executor(cfg: dict[str, Any]) -> CountingExecutor:
    """Build a counting noiseless Statevector executor for CDR classical sims.

    Why: CDR evaluates near-Clifford training circuits on a classical ideal
    simulator alongside the noisy quantum backend. Wrapping it in a separate
    CountingExecutor keeps classical simulation counts distinct from noisy runs.
    """
    n_qubits = int(cfg["circuit"]["n_qubits"])
    target_op = parse_observable(cfg["target_observable"], n_qubits)

    def _run(circuit: QuantumCircuit) -> float:
        assert_supported_gates(circuit)
        return ideal_expval(circuit, target_op)

    return CountingExecutor(_run)
