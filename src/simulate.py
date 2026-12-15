"""Ideal (Statevector) and noisy (DensityMatrix + readout + shots) simulation helpers.

Why this module exists:
Both the dataset builder and Mitiq executors must run through the exact same
noisy measurement pipeline:
  density matrix -> diagonal probabilities -> readout confusion (if configured)
  -> multinomial shot sampling (if shots is configured) -> Z expectations.
Computing all Z-type observables from that single probability/count vector
guarantees consistency and avoids redundant Aer simulations.
"""

from __future__ import annotations

import re
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, SparsePauliOp, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel

_Z_TOKEN_RE = re.compile(r"([IZ])(\d+)")
_PASS_MANAGER_CACHE: WeakKeyDictionary[AerSimulator, Any] = WeakKeyDictionary()


def build_density_matrix_simulator(noise_model: NoiseModel) -> AerSimulator:
    """Create an AerSimulator configured for exact noisy density-matrix simulation.

    Why: Using ``method='density_matrix'`` directly tracks mixed quantum states
    caused by gate errors and thermal relaxation before optional shot sampling.
    ``max_parallel_threads=1`` avoids OpenMP thread contention on 4-qubit states
    and inside joblib worker processes.
    """
    return AerSimulator(
        method="density_matrix",
        noise_model=noise_model,
        max_parallel_threads=1,
    )


def ideal_expval(circuit: QuantumCircuit, observable: SparsePauliOp) -> float:
    """Compute the exact noiseless expectation value <psi|O|psi> via Statevector.

    Why: Statevector simulation represents the pure quantum state without noise
    or measurement sampling error, giving the ground-truth target value in [-1, 1].
    """
    state = Statevector.from_instruction(circuit)
    return float(state.expectation_value(observable).real)


def noisy_density_matrix(
    circuit: QuantumCircuit, simulator: AerSimulator
) -> DensityMatrix:
    """Simulate a circuit with noise and return its final DensityMatrix.

    Why:
    - ``save_density_matrix()`` instructs Aer to output the full mixed-state
      matrix rho at the end of the circuit.
    - ``optimization_level=0`` ensures Qiskit's transpiler does not cancel, merge,
      or rewrite our RY/RZ/CX gates, preserving the intended circuit depth and
      noise profile.
    """
    circuit_with_save = circuit.copy()
    circuit_with_save.save_density_matrix()
    pm = _PASS_MANAGER_CACHE.get(simulator)
    if pm is None:
        pm = generate_preset_pass_manager(optimization_level=0, backend=simulator)
        _PASS_MANAGER_CACHE[simulator] = pm
    transpiled = pm.run(circuit_with_save)
    result = simulator.run(transpiled).result()
    return result.data(0)["density_matrix"]


def expval_from_rho(rho: DensityMatrix, observable: SparsePauliOp) -> float:
    """Compute Tr(rho * O) from a simulated DensityMatrix.

    Why: Evaluating Tr(rho * O) in memory lets one noisy Aer simulation yield
    the expectation values for all configured observables simultaneously.
    """
    return float(rho.expectation_value(observable).real)


def z_observable_eigenvalues(obs_str: str, n_qubits: int) -> np.ndarray:
    """Compute the length-2^n diagonal eigenvalue vector (+1/-1) for a Z-type Pauli.

    Why: Every Z-basis computational state |i> (in Qiskit little-endian order
    where bit q is qubit q) is an eigenstate of Z-products like 'Z0Z1' with
    eigenvalue (-1)^(parity of active qubits). Dot-producting with probabilities
    or sampled shot frequencies yields exact expectations for all observables at once.
    """
    matches = list(_Z_TOKEN_RE.finditer(obs_str))
    if not matches or "".join(m.group(0) for m in matches) != obs_str:
        raise ValueError(
            f"Observable {obs_str!r} is not a pure Z-type observable (I/Z only)."
        )

    active_qubits = [int(m.group(2)) for m in matches if m.group(1) == "Z"]
    indices = np.arange(1 << n_qubits, dtype=np.int64)
    parity = np.zeros(1 << n_qubits, dtype=np.int64)
    for q in active_qubits:
        if q < 0 or q >= n_qubits:
            raise ValueError(f"Qubit {q} out of range for n_qubits={n_qubits}.")
        parity ^= (indices >> q) & 1
    return np.where(parity == 0, 1.0, -1.0)


def apply_readout_confusion(
    probs: np.ndarray,
    readout_matrices: list[np.ndarray],
    n_qubits: int,
) -> np.ndarray:
    """Apply per-qubit 2x2 readout confusion matrices to a 2^n probability vector.

    Why: In Qiskit's little-endian indexing, reshaping ``probs`` to (2,)*n_qubits
    maps qubit q to tensor axis (n_qubits - 1 - q). Contracting each qubit axis
    with its confusion matrix M^{(q)} produces the exact noisy readout distribution.
    """
    if len(readout_matrices) != n_qubits:
        raise ValueError(
            f"Expected {n_qubits} readout matrices, got {len(readout_matrices)}."
        )

    tensor = np.asarray(probs, dtype=float).reshape([2] * n_qubits)
    for q, mat in enumerate(readout_matrices):
        axis = n_qubits - 1 - q
        tensor = np.tensordot(mat, tensor, axes=([1], [axis]))
        tensor = np.moveaxis(tensor, 0, axis)

    out = tensor.reshape(-1)
    out = np.clip(out, 0.0, None)
    total = float(out.sum())
    if total > 0.0:
        out = out / total
    return out


def noisy_expectations(
    circuit: QuantumCircuit,
    simulator: AerSimulator,
    obs_names: list[str],
    n_qubits: int,
    profile_cfg: dict[str, Any],
    shot_seed: int | None = None,
    readout_matrices: list[np.ndarray] | None = None,
    eigenvalue_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute noisy expectation values for all Z-type observables via one pipeline.

    Pipeline:
    1. Run density-matrix simulation -> exact diagonal state probabilities.
    2. Apply per-qubit readout confusion matrices if configured.
    3. Sample ``shots`` outcomes via multinomial(shots, probs) if shots != None.
    4. Compute every observable in ``obs_names`` from that SAME probability or
       sampled-frequency vector.
    """
    rho = noisy_density_matrix(circuit, simulator)
    probs = np.real(np.diag(np.asarray(rho.data)))
    probs = np.clip(probs, 0.0, None)
    total = float(probs.sum())
    if total > 0.0:
        probs = probs / total

    if readout_matrices is not None:
        probs = apply_readout_confusion(probs, readout_matrices, n_qubits)

    shots = profile_cfg.get("shots")
    if shots is not None:
        rng = np.random.default_rng(shot_seed)
        counts = rng.multinomial(int(shots), probs)
        dist = counts.astype(float) / float(shots)
    else:
        dist = probs

    results: dict[str, float] = {}
    for obs_name in obs_names:
        eigs = (
            eigenvalue_cache[obs_name]
            if eigenvalue_cache is not None and obs_name in eigenvalue_cache
            else z_observable_eigenvalues(obs_name, n_qubits)
        )
        results[obs_name] = float(np.dot(dist, eigs))
    return results
