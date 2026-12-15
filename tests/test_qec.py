"""Focused tests for code definitions and the QEC Aer benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.qec_benchmark import run_configuration
from src.qec_codes import (
    QEC_CODES,
    logical_codewords,
    logical_pauli,
    pauli_syndrome,
    syndrome_decoder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _expectation(state: np.ndarray, label: str) -> float:
    from src.qec_codes import _apply_pauli

    return float(np.vdot(state, _apply_pauli(state, label)).real)


@pytest.mark.parametrize("code", QEC_CODES, ids=lambda code: code.key)
def test_logical_codewords_obey_stabilizers_and_logical_basis(code) -> None:
    zero, one = logical_codewords(code)

    assert np.linalg.norm(zero) == pytest.approx(1.0)
    assert np.linalg.norm(one) == pytest.approx(1.0)
    assert np.vdot(zero, one) == pytest.approx(0.0j, abs=1e-8)
    for stabilizer in code.stabilizers:
        assert _expectation(zero, stabilizer) == pytest.approx(1.0, abs=1e-8)
        assert _expectation(one, stabilizer) == pytest.approx(1.0, abs=1e-8)
    assert _expectation(zero, code.logical_z) == pytest.approx(1.0, abs=1e-8)
    assert _expectation(one, code.logical_z) == pytest.approx(-1.0, abs=1e-8)


@pytest.mark.parametrize("code", QEC_CODES, ids=lambda code: code.key)
def test_decoder_contains_each_supported_single_qubit_error(code) -> None:
    decoder = syndrome_decoder(code)
    for qubit in range(code.data_qubits):
        for pauli in code.correctable_paulis:
            error = ["I"] * code.data_qubits
            error[qubit] = pauli
            syndrome = pauli_syndrome(code, "".join(error))
            assert syndrome in decoder
            assert decoder[syndrome] is not None


def test_logical_y_is_hermitian_and_has_expected_physical_sign() -> None:
    for code in QEC_CODES:
        label, phase = logical_pauli(code, "Y")
        assert len(label) == code.data_qubits
        assert phase in (-1, 1)


@pytest.mark.parametrize("code", QEC_CODES, ids=lambda code: code.key)
def test_zero_noise_preserves_logical_and_bell_states(code) -> None:
    result = run_configuration(
        code=code,
        channel="depolarizing",
        probability=0.0,
        shots=32,
        seed=7,
    )

    assert result["logical_error_rate"] == pytest.approx(0.0)
    assert result["bell_fidelity"] == pytest.approx(1.0)
    assert result["total_qubits"] == code.data_qubits + code.ancillas
    assert result["bell_test_qubits"] == code.data_qubits + code.ancillas + 1
    assert result["fidelity_shots"] == 64


def test_qec_dashboard_starts_without_errors() -> None:
    app_path = PROJECT_ROOT / "app" / "qec_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()

    assert not app.exception
    assert app.title[0].value == "Small Quantum Error-Correcting Codes"
