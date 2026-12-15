"""Unit and integration tests for Stage 3 Mitiq ZNE and CDR baselines.

Why this module exists:
Verifies gate-set preservation under Mitiq circuit conversions, zero-noise
consistency, execution-counter accuracy, parallel determinism, strict train/test
isolation (tune without test CSV; run without ideal_* columns), and resume safety.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from mitiq import cdr
from qiskit.qasm3 import dumps as qasm3_dumps

from scripts import run_baselines, tune_baselines
from src.circuits import random_circuit
from src.config_loader import load_config, validate_config
from src.executors import (
    SUPPORTED_NOISE_GATES,
    ideal_executor,
    noisy_executor,
)
from src.observables import parse_observable
from src.simulate import ideal_expval
from src.zne_baseline import (
    evaluate_zne_grid_for_circuit,
    fold_circuit,
    run_zne_single,
)
from src.cdr_baseline import derive_cdr_seed, run_cdr_single

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def _make_real_circuit_df(
    cfg: dict,
    depths: list[int],
    per_depth: int,
    split_name: str,
    seed: int,
) -> pd.DataFrame:
    """Generate a tiny real Qiskit circuit DataFrame with QASM3 strings."""
    rng = np.random.default_rng(seed)
    n_qubits = int(cfg["circuit"]["n_qubits"])
    profile = cfg["active_noise_profile"]
    p1 = float(cfg["noise_profiles"][profile]["p1"])
    p2 = float(cfg["noise_profiles"][profile]["p2"])

    noisy_exec = noisy_executor(cfg, profile_name=profile)
    ideal_exec = ideal_executor(cfg)
    obs_ops = {obs: parse_observable(obs, n_qubits) for obs in cfg["observables"]}
    target_obs = cfg["target_observable"]

    rows: list[dict] = []
    idx = 0
    for depth in depths:
        for _ in range(per_depth):
            c_seed = int(rng.integers(1, 1_000_000))
            qc = random_circuit(n_qubits, depth, np.random.default_rng(c_seed))
            noisy_t = float(noisy_exec(qc))
            ideal_t = float(ideal_exec(qc))
            row: dict = {
                "id": f"{profile}_{split_name}_{idx:04d}",
                "split": split_name,
                "seed_circuit": c_seed,
                "depth": int(depth),
                "n_cx": sum(1 for inst in qc.data if len(inst.qubits) == 2),
                "n_1q_gates": sum(1 for inst in qc.data if len(inst.qubits) == 1),
                "noise_profile": profile,
                "p1": p1,
                "p2": p2,
            }
            for obs, op in obs_ops.items():
                row[f"ideal_{obs}"] = ideal_expval(qc, op)
                row[f"noisy_{obs}"] = noisy_t if obs == target_obs else ideal_expval(qc, op)
            row["noisy_target"] = noisy_t
            row["ideal_target"] = ideal_t
            row["circuit_qasm"] = qasm3_dumps(qc)
            rows.append(row)
            idx += 1
    return pd.DataFrame(rows)


def test_zne_scale_1_reproduces_plain_noisy_value() -> None:
    """1. Folding at scale_factor=1 must match plain noisy execution within 1e-9."""
    cfg = load_config(CONFIG_PATH)
    qc = random_circuit(
        n_qubits=cfg["circuit"]["n_qubits"],
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    noisy_exec = noisy_executor(cfg, profile_name=cfg["active_noise_profile"])
    plain_val = noisy_exec(qc)
    folded_1 = fold_circuit(qc, scale_factor=1.0, fold_method=cfg["baselines"]["zne"]["fold"])
    folded_val = noisy_exec(folded_1)
    assert abs(folded_val - plain_val) <= 1.0e-9


def test_folded_and_cdr_circuits_only_use_noise_covered_gates() -> None:
    """2. Folded and CDR training circuits must only use gates in (ry, rz, cx)."""
    cfg = load_config(CONFIG_PATH)
    qc = random_circuit(
        n_qubits=cfg["circuit"]["n_qubits"],
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    for sf in (1.0, 2.0, 3.0, 5.0):
        folded = fold_circuit(qc, scale_factor=sf, fold_method="global")
        assert set(folded.count_ops().keys()).issubset(SUPPORTED_NOISE_GATES)

    cdr_circuits = cdr.generate_training_circuits(
        qc,
        num_training_circuits=5,
        fraction_non_clifford=0.3,
        random_state=cfg["project"]["seed"],
    )
    for tc in cdr_circuits:
        assert set(tc.count_ops().keys()).issubset(SUPPORTED_NOISE_GATES)


def test_zero_noise_zne_and_cdr_match_ideal_within_1e6() -> None:
    """3. With p1=p2=0, ZNE and CDR must both return the ideal value within 1e-6."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["noise_profiles"]["zero"] = {"p1": 0.0, "p2": 0.0}
    qc = random_circuit(
        n_qubits=cfg["circuit"]["n_qubits"],
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    noisy_exec = noisy_executor(cfg, profile_name="zero")
    ideal_exec = ideal_executor(cfg)
    true_ideal = ideal_exec(qc)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))

    zne_res = run_zne_single(
        circuit=qc,
        noisy_exec=noisy_exec,
        scale_factors=[1.0, 3.0],
        extrapolator="linear",
        fold_method="global",
        clip=clip,
    )
    assert zne_res["error"] is None
    assert zne_res["pred"] == pytest.approx(true_ideal, abs=1.0e-6)

    cdr_res = run_cdr_single(
        circuit=qc,
        noisy_exec=noisy_exec,
        ideal_exec=ideal_exec,
        num_training_circuits=6,
        fraction_non_clifford=0.3,
        fit_type="linear",
        cdr_seed=cfg["project"]["seed"],
        clip=clip,
    )
    assert cdr_res["error"] is None
    assert cdr_res["pred"] == pytest.approx(true_ideal, abs=1.0e-6)


def test_cdr_determinism_across_n_jobs(tmp_path: Path) -> None:
    """4. Same seed must produce identical CDR predictions with n_jobs=1 vs n_jobs=2."""
    base_cfg = copy.deepcopy(load_config(CONFIG_PATH))
    base_cfg["baselines"]["methods"] = ["cdr"]
    base_cfg["baselines"]["qasm_check_rows"] = 2

    train_df = _make_real_circuit_df(base_cfg, depths=[2, 3, 4], per_depth=2, split_name="train", seed=10)
    test_df = _make_real_circuit_df(base_cfg, depths=[6, 8], per_depth=2, split_name="test", seed=20)

    outputs: list[pd.DataFrame] = []
    for jobs in (1, 2):
        run_dir = tmp_path / f"jobs_{jobs}"
        raw_dir = run_dir / "raw"
        proc_dir = run_dir / "processed"
        results_dir = run_dir / "results"
        raw_dir.mkdir(parents=True)

        train_df.to_csv(raw_dir / "default_train.csv", index=False)
        test_df.to_csv(raw_dir / "default_test.csv", index=False)

        cfg_j = copy.deepcopy(base_cfg)
        cfg_j["baselines"]["n_jobs"] = jobs
        cfg_j["paths"] = {
            "raw": str(raw_dir),
            "processed": str(proc_dir),
            "models": str(run_dir / "models"),
            "results": str(results_dir),
            "figures": str(results_dir / "figures"),
        }
        cfg_file = run_dir / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg_j), encoding="utf-8")

        tune_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
        run_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
        outputs.append(pd.read_csv(proc_dir / "default" / "baselines_default_test.csv"))

    assert np.allclose(
        outputs[0]["cdr_pred"].to_numpy(),
        outputs[1]["cdr_pred"].to_numpy(),
        atol=1.0e-12,
    )


def test_run_baselines_works_without_ideal_columns_and_resumes(tmp_path: Path) -> None:
    """5 & 10. run_baselines works without ideal_* columns and resumes with no repeated work."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["baselines"]["n_jobs"] = 1
    cfg["baselines"]["qasm_check_rows"] = 2

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    results_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)

    train_df = _make_real_circuit_df(cfg, depths=[2, 3, 4], per_depth=2, split_name="train", seed=11)
    test_df = _make_real_circuit_df(cfg, depths=[6, 8], per_depth=2, split_name="test", seed=22)

    train_df.to_csv(raw_dir / "default_train.csv", index=False)
    # Remove all ideal_* columns from test CSV.
    non_ideal_cols = [c for c in test_df.columns if not c.startswith("ideal_")]
    test_df[non_ideal_cols].to_csv(raw_dir / "default_test.csv", index=False)

    cfg["paths"] = {
        "raw": str(raw_dir),
        "processed": str(proc_dir),
        "models": str(tmp_path / "models"),
        "results": str(results_dir),
        "figures": str(results_dir / "figures"),
    }
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    tune_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
    run_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])

    out_csv = proc_dir / "default" / "baselines_default_test.csv"
    first_df = pd.read_csv(out_csv)
    assert len(first_df) == 4

    # Running a second time must resume cleanly and give identical output.
    run_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
    second_df = pd.read_csv(out_csv)
    assert first_df.equals(second_df)


def test_tune_baselines_works_when_test_csv_missing(tmp_path: Path) -> None:
    """6. tune_baselines.py must succeed when the test CSV is absent."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["baselines"]["n_jobs"] = 1
    cfg["baselines"]["qasm_check_rows"] = 2

    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)

    train_df = _make_real_circuit_df(cfg, depths=[2, 3, 4], per_depth=2, split_name="train", seed=33)
    train_df.to_csv(raw_dir / "default_train.csv", index=False)
    assert not (raw_dir / "default_test.csv").exists()

    cfg["paths"] = {
        "raw": str(raw_dir),
        "processed": str(tmp_path / "processed"),
        "models": str(tmp_path / "models"),
        "results": str(results_dir),
        "figures": str(results_dir / "figures"),
    }
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    tune_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
    assert (results_dir / "tables" / "default" / "baseline_params.json").exists()


def test_run_baselines_refuses_without_baseline_params(tmp_path: Path) -> None:
    """7. run_baselines.py must exit non-zero if baseline_params.json is missing."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    raw_dir.mkdir(parents=True)

    cfg["paths"] = {
        "raw": str(raw_dir),
        "processed": str(tmp_path / "processed"),
        "models": str(tmp_path / "models"),
        "results": str(results_dir),
        "figures": str(results_dir / "figures"),
    }
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        run_baselines.main(["--config", str(cfg_file), "--profile", "default", "--fast"])
    assert exc_info.value.code != 0


def test_execution_counters_and_clip_bounds() -> None:
    """8 & 9. ZNE count == distinct scale factors, CDR count == n_train+1, outputs in clip."""
    cfg = load_config(CONFIG_PATH)
    qc = random_circuit(
        n_qubits=cfg["circuit"]["n_qubits"],
        depth=cfg["depth_split"]["train"]["min"],
        rng=np.random.default_rng(cfg["project"]["seed"]),
    )
    noisy_exec = noisy_executor(cfg, profile_name=cfg["active_noise_profile"])
    ideal_exec = ideal_executor(cfg)
    clip = (float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1]))

    sf_sets = [[1, 3, 5], [1, 3]]
    zne_res, total_distinct = evaluate_zne_grid_for_circuit(
        circuit=qc,
        noisy_exec=noisy_exec,
        scale_factor_sets=sf_sets,
        extrapolators=["linear", "richardson"],
        fold_method="global",
        clip=clip,
    )
    assert total_distinct == 3  # distinct scale factors {1, 3, 5}
    for val in zne_res.values():
        if np.isfinite(val["pred"]):
            assert clip[0] <= val["pred"] <= clip[1]

    n_train = 4
    cdr_seed = derive_cdr_seed(cfg["project"]["seed"], "test_id", n_train, 0.3)
    cdr_res = run_cdr_single(
        circuit=qc,
        noisy_exec=noisy_exec,
        ideal_exec=ideal_exec,
        num_training_circuits=n_train,
        fraction_non_clifford=0.3,
        fit_type="linear",
        cdr_seed=cdr_seed,
        clip=clip,
    )
    assert cdr_res["n_exec"] == n_train + 1
    assert cdr_res["n_ideal_exec"] == n_train
    if np.isfinite(cdr_res["pred"]):
        assert clip[0] <= cdr_res["pred"] <= clip[1]


def test_baselines_config_validation_errors() -> None:
    """Verify clear ValueErrors for invalid baselines config settings."""
    base = load_config(CONFIG_PATH)

    bad_method = copy.deepcopy(base)
    bad_method["baselines"]["methods"] = ["pec"]
    with pytest.raises(ValueError, match="Unknown baseline method"):
        validate_config(bad_method)

    bad_extrap = copy.deepcopy(base)
    bad_extrap["baselines"]["zne"]["extrapolators"] = ["cubic"]
    with pytest.raises(ValueError, match="Unknown extrapolator"):
        validate_config(bad_extrap)

    bad_poly2 = copy.deepcopy(base)
    bad_poly2["baselines"]["zne"]["scale_factor_sets"] = [[1, 3]]
    bad_poly2["baselines"]["zne"]["extrapolators"] = ["poly2"]
    with pytest.raises(ValueError, match="needs at least 3"):
        validate_config(bad_poly2)

    bad_frac = copy.deepcopy(base)
    bad_frac["baselines"]["cdr"]["fraction_non_clifford"] = [0.0]
    with pytest.raises(ValueError, match="fraction_non_clifford"):
        validate_config(bad_frac)

