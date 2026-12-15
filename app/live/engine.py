"""Live Lab simulation engine wrapping Stages 1-4 modules.

Why this module exists:
The Live Lab lets the user generate an arbitrary-depth random circuit and watch
raw noisy simulation, Mitiq ZNE, Mitiq CDR, and the trained ML model compete in
real time. Reusing the exact functions from src/ (random_circuit, ideal_expval,
noisy_expectations, run_zne_single, run_cdr_single, MitigationModel.predict)
guarantees 100% consistency with offline benchmarks.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.cdr_baseline import derive_cdr_seed, run_cdr_single
from src.circuits import random_circuit
from src.executors import ideal_executor, noisy_executor, qasm_to_circuit
from src.models import MitigationModel
from src.observables import parse_observable
from src.simulate import ideal_expval
from src.zne_baseline import run_zne_single


@dataclass
class LiveRunResult:
    """Typed output returned by running a single circuit in Live Lab."""

    depth: int
    circuit_seed: int
    profile: str
    ideal: float
    raw: float
    zne: float
    cdr: float
    ml: float
    errors: dict[str, float]
    noisy_runs: dict[str, int]
    timings_s: dict[str, float]
    failures: dict[str, str | None]
    circuit_image_bytes: bytes | None
    circuit_text_diagram: str
    n_cx: int
    n_1q_gates: int
    timed_out: bool = False


@st.cache_resource(show_spinner=False)
def _get_cached_executors(profile: str, config_key: str, cfg: dict[str, Any]) -> tuple[Any, Any]:
    """Cache noisy and ideal executors per profile without pickling simulators."""
    _ = config_key
    return noisy_executor(cfg, profile_name=profile), ideal_executor(cfg)


def derive_live_circuit_seed(project_seed: int, counter: int, depth: int) -> int:
    """Derive a reproducible circuit seed from config seed, counter, and depth."""
    ss = np.random.SeedSequence([int(project_seed), 7777, int(counter), int(depth)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _render_circuit_visuals(circuit: Any, max_layers: int) -> tuple[bytes | None, str]:
    """Render a capped circuit diagram (PNG bytes if matplotlib succeeds + text fallback)."""
    # Cap displayed circuit operations for readability on deep circuits.
    n_qubits = circuit.num_qubits
    ops_per_layer = (2 * n_qubits) + max(0, n_qubits - 1)
    max_ops = max_layers * ops_per_layer
    display_qc = circuit
    if len(circuit.data) > max_ops:
        display_qc = circuit.copy()
        display_qc.data = display_qc.data[:max_ops]

    text_diag = str(display_qc.draw(output="text", fold=100))
    png_bytes: bytes | None = None
    try:
        fig = display_qc.draw(output="mpl", fold=40)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        png_bytes = buf.getvalue()
        try:
            import matplotlib.pyplot as plt

            plt.close(fig)
        except Exception:
            pass
    except Exception:
        png_bytes = None

    return png_bytes, text_diag


def build_feature_row_from_circuit(
    circuit: Any,
    cfg: dict[str, Any],
    profile: str,
    depth: int,
    noisy_exec_all: dict[str, float],
) -> pd.DataFrame:
    """Construct a single-row DataFrame matching MitigationModel.predict's input schema."""
    target_obs = cfg["target_observable"]
    n_1q = sum(1 for inst in circuit.data if len(inst.qubits) == 1)
    n_cx = sum(1 for inst in circuit.data if len(inst.qubits) == 2)
    row: dict[str, Any] = {
        "depth": int(depth),
        "n_cx": int(n_cx),
        "n_1q_gates": int(n_1q),
        "noise_profile": profile,
    }
    for obs_name, val in noisy_exec_all.items():
        row[f"noisy_{obs_name}"] = float(val)
    row["noisy_target"] = float(noisy_exec_all[target_obs])
    return pd.DataFrame([row])


def run_live_circuit(
    cfg: dict[str, Any],
    profile: str,
    depth: int,
    counter: int,
    baseline_params: dict[str, Any],
    ml_model: MitigationModel | None,
    status_callback: Any | None = None,
) -> LiveRunResult:
    """Build one circuit and run Raw, ZNE, CDR, and ML end-to-end."""
    t_total_start = time.perf_counter()
    time_limit = float(cfg["dashboard"]["live_lab"]["time_limit_seconds"])
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))
    n_qubits = int(cfg["circuit"]["n_qubits"])
    project_seed = int(cfg["project"]["seed"])
    obs_names: list[str] = list(cfg["observables"])
    target_obs = str(cfg["target_observable"])

    if status_callback:
        status_callback("build", "Building random circuit...")
    t0 = time.perf_counter()
    c_seed = derive_live_circuit_seed(project_seed, counter, depth)
    circuit = random_circuit(
        n_qubits=n_qubits,
        depth=depth,
        rng=np.random.default_rng(c_seed),
        clifford=False,
    )
    png_bytes, text_diag = _render_circuit_visuals(
        circuit, max_layers=int(cfg["dashboard"]["live_lab"]["circuit_max_layers"])
    )
    n_cx = sum(1 for inst in circuit.data if len(inst.qubits) == 2)
    n_1q = sum(1 for inst in circuit.data if len(inst.qubits) == 1)
    t_build = time.perf_counter() - t0

    if status_callback:
        status_callback("noisy", "Running ideal & noisy simulators...")
    t0 = time.perf_counter()
    target_op = parse_observable(target_obs, n_qubits)
    ideal_val = float(ideal_expval(circuit, target_op))

    # Run all configured Z-type observables in one density-matrix pass for raw + ML features.
    from src.noise import build_noise_model_from_profile, build_readout_matrices
    from src.simulate import (
        build_density_matrix_simulator,
        noisy_expectations,
        z_observable_eigenvalues,
    )

    prof_cfg = cfg["noise_profiles"][profile]
    nm = build_noise_model_from_profile(prof_cfg, n_qubits, project_seed)
    ro = build_readout_matrices(prof_cfg, n_qubits, project_seed)
    sim = build_density_matrix_simulator(nm)
    eig_cache = {obs: z_observable_eigenvalues(obs, n_qubits) for obs in obs_names}
    noisy_all = noisy_expectations(
        circuit=circuit,
        simulator=sim,
        obs_names=obs_names,
        n_qubits=n_qubits,
        profile_cfg=prof_cfg,
        shot_seed=c_seed,
        readout_matrices=ro,
        eigenvalue_cache=eig_cache,
    )
    raw_val = float(noisy_all[target_obs])
    t_noisy = time.perf_counter() - t0

    # Prepare Mitiq executors for ZNE & CDR (consistent shot_seed if shots != None).
    noisy_exec = noisy_executor(cfg, profile_name=profile, shot_seed=c_seed if prof_cfg.get("shots") else None)
    ideal_exec = ideal_executor(cfg)

    zne_val = float("nan")
    zne_runs = 0
    zne_err: str | None = None
    t_zne = 0.0
    chosen_zne = baseline_params.get("chosen_zne")
    if chosen_zne is not None:
        if status_callback:
            status_callback("zne", "Running Mitiq ZNE...")
        t0 = time.perf_counter()
        z_res = run_zne_single(
            circuit=circuit,
            noisy_exec=noisy_exec,
            scale_factors=chosen_zne["scale_factors"],
            extrapolator=chosen_zne["extrapolator"],
            fold_method=chosen_zne["fold"],
            clip=clip,
        )
        zne_val = float(z_res["pred"])
        zne_runs = int(z_res["n_exec"])
        zne_err = z_res["error"]
        t_zne = time.perf_counter() - t0

    timed_out = (time.perf_counter() - t_total_start) > time_limit
    cdr_val = float("nan")
    cdr_runs = 0
    cdr_err: str | None = None
    t_cdr = 0.0
    chosen_cdr = baseline_params.get("chosen_cdr")
    if chosen_cdr is not None and not timed_out:
        if status_callback:
            status_callback("cdr", "Running Mitiq CDR...")
        t0 = time.perf_counter()
        cdr_seed = derive_cdr_seed(
            config_seed=project_seed,
            circuit_key=f"live_{c_seed}",
            num_training_circuits=int(chosen_cdr["num_training_circuits"]),
            fraction_non_clifford=float(chosen_cdr["fraction_non_clifford"]),
        )
        c_res = run_cdr_single(
            circuit=circuit,
            noisy_exec=noisy_exec,
            ideal_exec=ideal_exec,
            num_training_circuits=int(chosen_cdr["num_training_circuits"]),
            fraction_non_clifford=float(chosen_cdr["fraction_non_clifford"]),
            fit_type=str(chosen_cdr["fit"]),
            cdr_seed=cdr_seed,
            clip=clip,
        )
        cdr_val = float(c_res["pred"])
        cdr_runs = int(c_res["n_exec"])
        cdr_err = c_res["error"]
        t_cdr = time.perf_counter() - t0
    elif timed_out:
        cdr_err = f"Skipped because elapsed time exceeded {time_limit}s limit."

    ml_val = float("nan")
    ml_err: str | None = None
    t_ml = 0.0
    if ml_model is not None:
        if status_callback:
            status_callback("ml", "Running ML predictor...")
        t0 = time.perf_counter()
        try:
            row_df = build_feature_row_from_circuit(
                circuit=circuit,
                cfg=cfg,
                profile=profile,
                depth=depth,
                noisy_exec_all=noisy_all,
            )
            ml_val = float(ml_model.predict(row_df)[0])
        except Exception as exc:
            ml_err = f"{type(exc).__name__}: {exc}"
        t_ml = time.perf_counter() - t0
    else:
        ml_err = "ML model not available for this profile."

    values = {
        "raw_noisy": raw_val,
        "ZNE": zne_val,
        "CDR": cdr_val,
        "ML": ml_val,
    }
    errors = {
        k: (abs(v - ideal_val) if np.isfinite(v) else float("nan"))
        for k, v in values.items()
    }

    return LiveRunResult(
        depth=int(depth),
        circuit_seed=c_seed,
        profile=profile,
        ideal=ideal_val,
        raw=raw_val,
        zne=zne_val,
        cdr=cdr_val,
        ml=ml_val,
        errors=errors,
        noisy_runs={"raw_noisy": 1, "ZNE": zne_runs, "CDR": cdr_runs, "ML": 1},
        timings_s={
            "build": t_build,
            "noisy": t_noisy,
            "zne": t_zne,
            "cdr": t_cdr,
            "ml": t_ml,
            "total": time.perf_counter() - t_total_start,
        },
        failures={"ZNE": zne_err, "CDR": cdr_err, "ML": ml_err},
        circuit_image_bytes=png_bytes,
        circuit_text_diagram=text_diag,
        n_cx=n_cx,
        n_1q_gates=n_1q,
        timed_out=timed_out,
    )


def verify_dataset_row_consistency(
    cfg: dict[str, Any],
    profile: str,
    row: pd.Series,
) -> dict[str, Any]:
    """Re-simulate a dataset row through noisy_executor and compare to CSV noisy_target."""
    qc = qasm_to_circuit(str(row["circuit_qasm"]))
    shot_seed = int(row["seed_circuit"]) if "seed_circuit" in row else None
    exec_fn = noisy_executor(cfg, profile_name=profile, shot_seed=shot_seed)
    live_noisy = float(exec_fn(qc))
    csv_noisy = float(row["noisy_target"])
    diff = abs(live_noisy - csv_noisy)
    return {
        "id": str(row["id"]),
        "depth": int(row["depth"]),
        "csv_noisy": csv_noisy,
        "live_noisy": live_noisy,
        "abs_diff": diff,
        "within_1e9": bool(diff <= 1.0e-9),
    }

