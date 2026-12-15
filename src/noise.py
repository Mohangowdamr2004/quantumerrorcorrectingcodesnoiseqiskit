"""Noise model and readout error construction for Qiskit Aer simulations.

Why this module exists:
Real NISQ hardware suffers more than uniform depolarizing noise:
- Qubits and couplers have device-to-device variation (per_qubit_spread),
- Idle/active qubits undergo amplitude & phase damping (T1/T2 thermal relaxation),
- Two-qubit gates suffer systematic coherent ZZ over-rotations,
- Measurements suffer asymmetric readout bit-flip errors (p01 vs p10).
Supporting both simple depolarizing profiles ('default', 'low', 'high') and
realistic profiles via optional config keys keeps 'default' 100% unchanged while
enabling realistic stress tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qiskit.circuit.library import RZZGate
from qiskit.quantum_info import SuperOp
from qiskit_aer.noise import (
    NoiseModel,
    QuantumError,
    coherent_unitary_error,
    depolarizing_error,
    thermal_relaxation_error,
)

# Dedicated SeedSequence domain tags so noise/readout variation never alters
# circuit-generation RNG streams.
_GATE_SPREAD_SEED_TAG = 9001
_READOUT_SPREAD_SEED_TAG = 9002


def build_noise_model(p1: float, p2: float) -> NoiseModel:
    """Create a uniform Qiskit Aer NoiseModel with 1-qubit and 2-qubit depolarizing errors.

    Why: Preserved unchanged for simple profiles ('default', 'low', 'high') and
    smoke tests so Prompt-1 datasets remain bit-for-bit reproducible.
    """
    if not (0.0 <= p1 <= 1.0):
        raise ValueError(f"p1 must be in [0, 1], got {p1}.")
    if not (0.0 <= p2 <= 1.0):
        raise ValueError(f"p2 must be in [0, 1], got {p2}.")

    noise_model = NoiseModel()
    error_1q = depolarizing_error(p1, 1)
    error_2q = depolarizing_error(p2, 2)

    noise_model.add_all_qubit_quantum_error(error_1q, ["ry", "rz"])
    noise_model.add_all_qubit_quantum_error(error_2q, ["cx"])
    return noise_model


def build_noise_model_from_profile(
    profile_cfg: dict[str, Any],
    n_qubits: int,
    project_seed: int,
) -> NoiseModel:
    """Build an Aer NoiseModel from a profile dict (simple or realistic).

    Why: If the profile defines only ``p1`` and ``p2`` (plus optional ``shots``),
    this delegates directly to ``build_noise_model(p1, p2)`` so simple profiles
    are unaffected. When ``per_qubit_spread``, ``thermal_relaxation``, or
    ``coherent`` keys are present, it composes per-qubit/per-pair channels.
    """
    p1 = float(profile_cfg["p1"])
    p2 = float(profile_cfg["p2"])
    spread = float(profile_cfg.get("per_qubit_spread") or 0.0)
    thermal_cfg = profile_cfg.get("thermal_relaxation")
    coherent_cfg = profile_cfg.get("coherent")

    if spread == 0.0 and thermal_cfg is None and coherent_cfg is None:
        return build_noise_model(p1=p1, p2=p2)

    rng = np.random.default_rng(
        np.random.SeedSequence([int(project_seed), _GATE_SPREAD_SEED_TAG])
    )
    noise_model = NoiseModel()

    if thermal_cfg is not None:
        t1_ns = float(thermal_cfg["t1_us"]) * 1000.0
        t2_ns = float(thermal_cfg["t2_us"]) * 1000.0
        gate_1q_ns = float(thermal_cfg["gate_time_1q_ns"])
        gate_2q_ns = float(thermal_cfg["gate_time_2q_ns"])
        therm_1q = thermal_relaxation_error(t1_ns, t2_ns, gate_1q_ns)
        therm_2q_single = thermal_relaxation_error(t1_ns, t2_ns, gate_2q_ns)
        therm_2q = therm_2q_single.tensor(therm_2q_single)
    else:
        therm_1q = None
        therm_2q = None

    coherent_2q = (
        coherent_unitary_error(RZZGate(float(coherent_cfg["cx_zz_angle_rad"])).to_matrix())
        if coherent_cfg is not None
        else None
    )

    # 1-qubit gate errors per qubit
    for q in range(n_qubits):
        p1_q = p1 * float(rng.uniform(1.0 - spread, 1.0 + spread)) if spread > 0.0 else p1
        p1_q = float(np.clip(p1_q, 0.0, 1.0))
        err_1q = depolarizing_error(p1_q, 1)
        if therm_1q is not None:
            err_1q = QuantumError(SuperOp(err_1q.compose(therm_1q)))
        noise_model.add_quantum_error(err_1q, ["ry", "rz"], [q])

    # 2-qubit CX errors per qubit pair (registered for both orientations)
    for a in range(n_qubits):
        for b in range(a + 1, n_qubits):
            p2_pair = (
                p2 * float(rng.uniform(1.0 - spread, 1.0 + spread)) if spread > 0.0 else p2
            )
            p2_pair = float(np.clip(p2_pair, 0.0, 1.0))
            err_2q = depolarizing_error(p2_pair, 2)
            if therm_2q is not None:
                err_2q = err_2q.compose(therm_2q)
            if coherent_2q is not None:
                err_2q = err_2q.compose(coherent_2q)
            if therm_2q is not None or coherent_2q is not None:
                # Convert multi-Kraus product (up to 144 Kraus ops) to a single SuperOp
                # so Aer applies one 16x16 channel matrix per CX instead of 144 ops.
                err_2q = QuantumError(SuperOp(err_2q))
            noise_model.add_quantum_error(err_2q, ["cx"], [a, b])
            noise_model.add_quantum_error(err_2q, ["cx"], [b, a])

    return noise_model


def build_readout_matrices(
    profile_cfg: dict[str, Any],
    n_qubits: int,
    project_seed: int,
) -> list[np.ndarray] | None:
    """Build per-qubit 2x2 readout confusion matrices if readout noise is configured.

    Column j gives the probability distribution over measured bits {0, 1} given
    true computational state |j>:
        M = [[1 - p01, p10],
             [p01,     1 - p10]]
    Why: Applying asymmetric readout confusion (p10 != p01) shifts Z expectation
    values systematically, which simple uniform rescaling cannot fully undo.
    """
    ro_cfg = profile_cfg.get("readout")
    if ro_cfg is None:
        return None

    p01 = float(ro_cfg["p01"])
    p10 = float(ro_cfg["p10"])
    spread = float(ro_cfg.get("per_qubit_spread") or 0.0)
    rng = np.random.default_rng(
        np.random.SeedSequence([int(project_seed), _READOUT_SPREAD_SEED_TAG])
    )

    matrices: list[np.ndarray] = []
    for _ in range(n_qubits):
        p01_q = p01 * float(rng.uniform(1.0 - spread, 1.0 + spread)) if spread > 0.0 else p01
        p10_q = p10 * float(rng.uniform(1.0 - spread, 1.0 + spread)) if spread > 0.0 else p10
        p01_q = float(np.clip(p01_q, 0.0, 0.5))
        p10_q = float(np.clip(p10_q, 0.0, 0.5))
        mat = np.array(
            [
                [1.0 - p01_q, p10_q],
                [p01_q, 1.0 - p10_q],
            ],
            dtype=float,
        )
        matrices.append(mat)
    return matrices
