"""Stabilizer definitions and logical-state preparation for small QEC codes.

Pauli labels use left-to-right order q0, q1, ... (rather than Qiskit's
display-order convention). Keeping that convention explicit makes syndrome
calculation and logical-observable readout easy to audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class QECCode:
    key: str
    name: str
    data_qubits: int
    ancillas: int
    stabilizers: tuple[str, ...]
    logical_x: str
    logical_z: str
    correctable_paulis: tuple[str, ...]


QEC_CODES = (
    QECCode(
        key="repetition_bit",
        name="Repetition (bit-flip)",
        data_qubits=3,
        ancillas=2,
        stabilizers=("ZZI", "IZZ"),
        logical_x="XXX",
        logical_z="ZZZ",
        correctable_paulis=("X",),
    ),
    QECCode(
        key="repetition_phase",
        name="Repetition (phase-flip)",
        data_qubits=3,
        ancillas=2,
        stabilizers=("XXI", "IXX"),
        logical_x="ZZZ",
        logical_z="XXX",
        correctable_paulis=("Z",),
    ),
    QECCode(
        key="five_qubit",
        name="Five-qubit perfect",
        data_qubits=5,
        ancillas=4,
        stabilizers=("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"),
        logical_x="XXXXX",
        logical_z="ZZZZZ",
        correctable_paulis=("X", "Y", "Z"),
    ),
    QECCode(
        key="steane",
        name="Steane [[7,1,3]]",
        data_qubits=7,
        ancillas=6,
        stabilizers=(
            "XXXXIII",
            "XXIIXXI",
            "XIXIXIX",
            "ZZZZIII",
            "ZZIIZZI",
            "ZIZIZIZ",
        ),
        logical_x="XXXXXXX",
        logical_z="ZZZZZZZ",
        correctable_paulis=("X", "Y", "Z"),
    ),
    QECCode(
        key="shor",
        name="Shor [[9,1,3]]",
        data_qubits=9,
        ancillas=8,
        stabilizers=(
            "ZZIIIIIII",
            "IZZIIIIII",
            "IIIZZIIII",
            "IIIIZZIII",
            "IIIIIIZZI",
            "IIIIIIIZZ",
            "XXXXXXIII",
            "IIIXXXXXX",
        ),
        logical_x="ZIIZIIZII",
        logical_z="XXXXXXXXX",
        correctable_paulis=("X", "Y", "Z"),
    ),
)


def get_code(key: str) -> QECCode:
    """Return a code definition by its stable key."""
    for code in QEC_CODES:
        if code.key == key:
            return code
    raise ValueError(f"Unknown QEC code {key!r}. Available: {[c.key for c in QEC_CODES]}")


def pauli_syndrome(code: QECCode, error: str) -> tuple[int, ...]:
    """Return one bit per stabilizer; 1 means the error anticommutes with it."""
    if len(error) != code.data_qubits or any(c not in "IXYZ" for c in error):
        raise ValueError(f"Invalid {code.data_qubits}-qubit Pauli error {error!r}.")
    return tuple(
        int(
            sum(
                left != "I" and right != "I" and left != right
                for left, right in zip(error, stabilizer)
            )
            % 2
        )
        for stabilizer in code.stabilizers
    )


def syndrome_decoder(code: QECCode) -> dict[tuple[int, ...], tuple[int, str] | None]:
    """Build a minimum-weight single-qubit decoder for the supported errors."""
    decoder: dict[tuple[int, ...], tuple[int, str] | None] = {
        (0,) * len(code.stabilizers): None
    }
    for qubit in range(code.data_qubits):
        for pauli in code.correctable_paulis:
            error = ["I"] * code.data_qubits
            error[qubit] = pauli
            syndrome = pauli_syndrome(code, "".join(error))
            decoder.setdefault(syndrome, (qubit, pauli))
    return decoder


def _apply_pauli(state: np.ndarray, label: str) -> np.ndarray:
    """Apply a q0-first Pauli label to a statevector in little-endian order."""
    result = np.zeros_like(state, dtype=np.complex128)
    for basis, amplitude in enumerate(state):
        if amplitude == 0:
            continue
        target = basis
        phase = 1.0 + 0.0j
        for qubit, pauli in enumerate(label):
            bit = (basis >> qubit) & 1
            if pauli in "XY":
                target ^= 1 << qubit
            if pauli == "Z":
                phase *= -1.0 if bit else 1.0
            elif pauli == "Y":
                phase *= -1.0j if bit else 1.0j
        result[target] += phase * amplitude
    return result


@lru_cache(maxsize=None)
def logical_codewords(code: QECCode) -> tuple[np.ndarray, np.ndarray]:
    """Prepare |0_L> and |1_L> by projecting onto the code stabilizers."""
    state = np.zeros(1 << code.data_qubits, dtype=np.complex128)
    state[0] = 1.0
    for generator in (*code.stabilizers, code.logical_z):
        state = (state + _apply_pauli(state, generator)) / 2.0

    norm = float(np.linalg.norm(state))
    if norm < 1e-12:
        raise ValueError(f"Could not prepare logical state for code {code.name!r}.")
    zero = state / norm
    one = _apply_pauli(zero, code.logical_x)
    return zero, one


def logical_pauli(code: QECCode, pauli: str) -> tuple[str, int]:
    """Return the physical Pauli string and its global sign for a logical Pauli."""
    if pauli == "X":
        return code.logical_x, 1
    if pauli == "Z":
        return code.logical_z, 1
    if pauli != "Y":
        raise ValueError(f"Logical Pauli must be X, Y, or Z, got {pauli!r}.")

    factors: list[str] = []
    phase_power = 1
    for x_factor, z_factor in zip(code.logical_x, code.logical_z):
        if x_factor != "I" and z_factor != "I":
            factors.append("Y")
            if (x_factor, z_factor) == ("X", "Z"):
                phase_power -= 1
            elif (x_factor, z_factor) == ("Z", "X"):
                phase_power += 1
            else:
                raise ValueError(f"Unsupported logical Pauli factors for {code.name!r}.")
        else:
            factors.append(x_factor if x_factor != "I" else z_factor)
    phase_power %= 4
    if phase_power not in (0, 2):
        raise ValueError(f"Logical Y for {code.name!r} is not Hermitian.")
    return "".join(factors), 1 if phase_power == 0 else -1
