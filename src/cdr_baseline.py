"""Clifford Data Regression (CDR) baseline powered by Mitiq.

Why this module exists:
Near-Clifford circuits (where most single-qubit rotations are replaced with
Clifford gates) can be simulated efficiently on classical computers while still
suffering similar noise on quantum hardware. CDR fits a linear map from noisy
to ideal expectation values on these training copies and applies it to the
target non-Clifford circuit.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Any

import numpy as np
from mitiq import cdr
from qiskit import QuantumCircuit

from src.executors import CountingExecutor, assert_supported_gates


def derive_cdr_seed(
    config_seed: int,
    circuit_key: int | str,
    num_training_circuits: int,
    fraction_non_clifford: float,
) -> int:
    """Derive a deterministic 32-bit seed independent of row order or worker count.

    Why: Parallel joblib workers process circuits out of order. Hashing the
    config seed together with the circuit's unique identifier and CDR setting
    ensures identical CDR training circuits regardless of ``n_jobs``.
    """
    payload = (
        f"{int(config_seed)}:{circuit_key}:{int(num_training_circuits)}:"
        f"{float(fraction_non_clifford):.6f}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def run_cdr_single(
    circuit: QuantumCircuit,
    noisy_exec: CountingExecutor,
    ideal_exec: CountingExecutor,
    num_training_circuits: int,
    fraction_non_clifford: float,
    fit_type: str,
    cdr_seed: int,
    clip: tuple[float, float],
) -> dict[str, Any]:
    """Run Mitiq CDR on a single circuit and return prediction + execution counts.

    Why:
    - Generates ``num_training_circuits`` near-Clifford copies and validates
      that all gates remain within our noise model (ry, rz, cx).
    - Counts ``num_training_circuits + 1`` noisy runs (the target circuit plus
      all training circuits) and ``num_training_circuits`` classical ideal runs.
    - Records NaN + error message if curve fitting fails rather than hiding it.
    """
    if fit_type != "linear":
        raise ValueError(f"Unsupported CDR fit type {fit_type!r}; expected 'linear'.")

    noisy_exec.reset()
    ideal_exec.reset()

    try:
        # Pre-check generated CDR training circuits to guarantee gate coverage.
        preview_circuits = cdr.generate_training_circuits(
            circuit,
            num_training_circuits=int(num_training_circuits),
            fraction_non_clifford=float(fraction_non_clifford),
            random_state=int(cdr_seed),
        )
        for tc in preview_circuits:
            assert_supported_gates(tc)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw_val = float(
                cdr.execute_with_cdr(
                    circuit,
                    noisy_exec,
                    simulator=ideal_exec,
                    num_training_circuits=int(num_training_circuits),
                    fraction_non_clifford=float(fraction_non_clifford),
                    fit_function=cdr.linear_fit_function,
                    random_state=int(cdr_seed),
                )
            )
    except Exception as exc:
        return {
            "pred": float("nan"),
            "error": f"{type(exc).__name__}: {exc}",
            "n_exec": int(noisy_exec.count),
            "n_ideal_exec": int(ideal_exec.count),
        }

    if not np.isfinite(raw_val):
        return {
            "pred": float("nan"),
            "error": f"CDR returned non-finite value ({raw_val})",
            "n_exec": int(noisy_exec.count),
            "n_ideal_exec": int(ideal_exec.count),
        }

    clipped = float(np.clip(raw_val, float(clip[0]), float(clip[1])))
    return {
        "pred": clipped,
        "error": None,
        "n_exec": int(noisy_exec.count),
        "n_ideal_exec": int(ideal_exec.count),
    }

