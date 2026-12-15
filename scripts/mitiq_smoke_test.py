"""Step 0 Mitiq compatibility smoke test against installed Qiskit and Aer.

Why this script exists:
Mitiq converts Qiskit circuits to Cirq internally and back to Qiskit. Across
Qiskit 2.x and Mitiq 1.x releases, gate conversions or signature changes can
silently break noise models (e.g. rewriting 'ry' into 'u3' which our NoiseModel
does not cover). This smoke test verifies Mitiq compatibility end-to-end on one
real circuit from the training CSV before running any large experiment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mitiq
import pandas as pd
import qiskit
from mitiq import cdr, zne

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config
from src.executors import (
    SUPPORTED_NOISE_GATES,
    ideal_executor,
    noisy_executor,
    qasm_to_circuit,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Mitiq compatibility smoke test."""
    parser = argparse.ArgumentParser(description="Verify Mitiq ZNE & CDR compatibility.")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config YAML.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Noise profile (defaults to active_noise_profile).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run ZNE and CDR smoke checks on 1 circuit from the training CSV."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    profile = args.profile or cfg["active_noise_profile"]

    print(f"Qiskit version: {qiskit.__version__}")
    print(f"Mitiq version:  {mitiq.__version__}")

    train_csv = Path(cfg["paths"]["raw"]) / f"{profile}_train.csv"
    df = pd.read_csv(train_csv, nrows=1)
    row = df.iloc[0]
    circuit = qasm_to_circuit(row["circuit_qasm"])
    plain_noisy = float(row["noisy_target"])
    ideal_saved = float(row["ideal_target"])

    noisy_exec = noisy_executor(cfg, profile_name=profile)
    ideal_exec = ideal_executor(cfg)

    # Check (a): scale-1 folded circuit equals plain noisy value within 1e-9.
    folded_1 = zne.scaling.fold_global(circuit, scale_factor=1.0)
    folded_3 = zne.scaling.fold_global(circuit, scale_factor=3.0)
    folded_5 = zne.scaling.fold_global(circuit, scale_factor=5.0)

    is_qiskit_zne = all(
        isinstance(c, qiskit.QuantumCircuit) for c in (folded_1, folded_3, folded_5)
    )
    zne_gates_ok = all(
        set(c.count_ops().keys()).issubset(SUPPORTED_NOISE_GATES)
        for c in (folded_1, folded_3, folded_5)
    )
    val_1 = noisy_exec(folded_1)
    scale1_match = abs(val_1 - plain_noisy) <= 1.0e-9

    # Run Mitiq ZNE with LinearFactory on [1, 3, 5].
    noisy_exec.reset()
    zne_val = zne.execute_with_zne(
        circuit,
        noisy_exec,
        factory=zne.LinearFactory(scale_factors=[1, 3, 5]),
        scale_noise=zne.scaling.fold_global,
    )
    zne_calls = noisy_exec.count

    # Check (b) & (c): CDR training circuits come back as Qiskit circuits with only supported gates.
    cdr_circuits = cdr.generate_training_circuits(
        circuit,
        num_training_circuits=5,
        fraction_non_clifford=0.3,
        random_state=cfg["project"]["seed"],
    )
    is_qiskit_cdr = all(isinstance(c, qiskit.QuantumCircuit) for c in cdr_circuits)
    cdr_gates_ok = all(
        set(c.count_ops().keys()).issubset(SUPPORTED_NOISE_GATES)
        for c in cdr_circuits
    )

    noisy_exec.reset()
    ideal_exec.reset()
    cdr_val = cdr.execute_with_cdr(
        circuit,
        noisy_exec,
        simulator=ideal_exec,
        num_training_circuits=5,
        fraction_non_clifford=0.3,
        random_state=cfg["project"]["seed"],
    )
    cdr_calls = noisy_exec.count
    cdr_ideal_calls = ideal_exec.count

    checks = [
        (
            "1. Scale-1 execution equals plain noisy within 1e-9",
            scale1_match,
            f"val_1={val_1:.10f}, plain_noisy={plain_noisy:.10f}, diff={abs(val_1 - plain_noisy):.2e}",
        ),
        (
            "2. ZNE folded circuits return Qiskit QuantumCircuit",
            is_qiskit_zne,
            f"types={[type(c).__name__ for c in (folded_1, folded_3, folded_5)]}",
        ),
        (
            "3. ZNE folded circuits use only noise-covered gates (ry, rz, cx)",
            zne_gates_ok,
            f"ops_scale3={dict(folded_3.count_ops())}",
        ),
        (
            "4. CDR training circuits return Qiskit QuantumCircuit",
            is_qiskit_cdr,
            f"n={len(cdr_circuits)}, type={type(cdr_circuits[0]).__name__}",
        ),
        (
            "5. CDR training circuits use only noise-covered gates (ry, rz, cx)",
            cdr_gates_ok,
            f"ops_sample={dict(cdr_circuits[0].count_ops())}",
        ),
        (
            "6. Mitiq ZNE & CDR execute end-to-end",
            bool(zne_calls == 3 and cdr_calls == 6),
            f"ideal={ideal_saved:.5f}, noisy={plain_noisy:.5f}, "
            f"zne={zne_val:.5f} (calls={zne_calls}), "
            f"cdr={cdr_val:.5f} (noisy_calls={cdr_calls}, ideal_calls={cdr_ideal_calls})",
        ),
    ]

    print("\n=== Mitiq Compatibility Smoke Test ===")
    all_passed = True
    for label, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label} -> {detail}")
        if not passed:
            all_passed = False

    print("Path used: Official Mitiq API (mitiq.zne + mitiq.cdr).")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()

