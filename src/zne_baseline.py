"""Zero-Noise Extrapolation (ZNE) baseline powered by Mitiq.

Why this module exists:
ZNE intentionally amplifies circuit noise by folding gates (e.g., G -> G G^dagger G
so the logical unitary is unchanged while gate errors triple), measures the
expectation value at several scale factors, and extrapolates back to scale 0.
Running each distinct scale factor ONCE per circuit and caching results lets us
evaluate many (scale_factor_set, extrapolator) combinations without re-simulating.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from mitiq import zne
from qiskit import QuantumCircuit

from src.executors import CountingExecutor, assert_supported_gates

_MIN_POINTS = {
    "linear": 2,
    "richardson": 2,
    "exponential": 3,
    "poly2": 3,
}


def fold_circuit(
    circuit: QuantumCircuit,
    scale_factor: float,
    fold_method: str = "global",
) -> QuantumCircuit:
    """Apply Mitiq gate folding to amplify circuit noise by ``scale_factor``.

    Why: Global folding appends (U^dagger U)^k blocks so hardware/simulator errors
    scale up predictably while the ideal unitary remains identical.
    """
    if fold_method != "global":
        raise ValueError(f"Unsupported ZNE fold method {fold_method!r}; expected 'global'.")

    folded = zne.scaling.fold_global(circuit, scale_factor=float(scale_factor))
    assert_supported_gates(folded)
    return folded


def extrapolate_from_cached(
    scale_factors: list[float],
    exp_values: list[float],
    extrapolator: str,
    clip: tuple[float, float],
) -> tuple[float, str | None]:
    """Extrapolate cached noisy expectation values to zero noise.

    Why: Returning ``(nan, reason)`` instead of silently falling back to noisy
    values makes extrapolation failures visible and auditable across methods.
    """
    sfs = [float(s) for s in scale_factors]
    vals = [float(v) for v in exp_values]

    if extrapolator not in _MIN_POINTS:
        return float("nan"), f"Unknown extrapolator: {extrapolator!r}"
    if len(sfs) < _MIN_POINTS[extrapolator]:
        return (
            float("nan"),
            f"{extrapolator} requires >= {_MIN_POINTS[extrapolator]} scale factors (got {len(sfs)})",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if extrapolator == "linear":
                raw = float(zne.LinearFactory.extrapolate(sfs, vals))
            elif extrapolator == "richardson":
                raw = float(zne.RichardsonFactory.extrapolate(sfs, vals))
            elif extrapolator == "poly2":
                raw = float(zne.PolyFactory.extrapolate(sfs, vals, order=2))
            else:  # exponential
                raw = float(zne.ExpFactory.extrapolate(sfs, vals))
    except Exception as exc:
        return float("nan"), f"{type(exc).__name__}: {exc}"

    if not np.isfinite(raw):
        return float("nan"), f"{extrapolator} returned non-finite value ({raw})"

    clipped = float(np.clip(raw, float(clip[0]), float(clip[1])))
    return clipped, None


def evaluate_zne_grid_for_circuit(
    circuit: QuantumCircuit,
    noisy_exec: CountingExecutor,
    scale_factor_sets: list[list[float]],
    extrapolators: list[str],
    fold_method: str,
    clip: tuple[float, float],
) -> tuple[dict[tuple[tuple[float, ...], str], dict[str, Any]], int]:
    """Run all distinct scale factors once for a circuit and evaluate all ZNE combos.

    Why: Multiple scale-factor sets (e.g. [1,3,5], [1,3], [1,2,3]) share scale
    factors like 1 and 3, and all 4 extrapolators reuse the exact same noisy runs.
    Caching avoids redundant quantum simulations while recording each combo's
    standalone execution cost (len(scale_factor_set)).
    """
    distinct_sfs = sorted({float(sf) for sf_set in scale_factor_sets for sf in sf_set})
    cache: dict[float, float] = {}

    noisy_exec.reset()
    for sf in distinct_sfs:
        folded = fold_circuit(circuit, scale_factor=sf, fold_method=fold_method)
        cache[sf] = float(noisy_exec(folded))
    total_distinct_execs = noisy_exec.count

    results: dict[tuple[tuple[float, ...], str], dict[str, Any]] = {}
    for sf_set in scale_factor_sets:
        sf_tuple = tuple(float(sf) for sf in sf_set)
        cached_vals = [cache[sf] for sf in sf_tuple]
        for ext in extrapolators:
            pred, err_reason = extrapolate_from_cached(
                scale_factors=list(sf_tuple),
                exp_values=cached_vals,
                extrapolator=ext,
                clip=clip,
            )
            results[(sf_tuple, ext)] = {
                "pred": pred,
                "error": err_reason,
                "n_exec": len(sf_tuple),
            }

    return results, total_distinct_execs


def run_zne_single(
    circuit: QuantumCircuit,
    noisy_exec: CountingExecutor,
    scale_factors: list[float],
    extrapolator: str,
    fold_method: str,
    clip: tuple[float, float],
) -> dict[str, Any]:
    """Evaluate a single chosen ZNE configuration on one circuit.

    Why: Used during test evaluation after tuning picks the winning ZNE setup.
    """
    sfs = [float(s) for s in scale_factors]
    noisy_exec.reset()
    vals: list[float] = []
    for sf in sfs:
        folded = fold_circuit(circuit, scale_factor=sf, fold_method=fold_method)
        vals.append(float(noisy_exec(folded)))
    n_exec = noisy_exec.count

    pred, err_reason = extrapolate_from_cached(
        scale_factors=sfs,
        exp_values=vals,
        extrapolator=extrapolator,
        clip=clip,
    )
    return {
        "pred": pred,
        "error": err_reason,
        "n_exec": n_exec,
    }

