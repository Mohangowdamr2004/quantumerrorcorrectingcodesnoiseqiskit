"""Observable string parser converting labels like 'Z0Z1' into Qiskit SparsePauliOp.

Why this module exists:
Qiskit orders Pauli strings right-to-left (little-endian): the rightmost
character acts on qubit 0 and the leftmost character acts on qubit (n_qubits - 1).
Putting this conversion in one tested function avoids silent qubit-indexing bugs.
"""

from __future__ import annotations

import re

from qiskit.quantum_info import SparsePauliOp

_TOKEN_RE = re.compile(r"([IXYZ])(\d+)")


def parse_observable(obs_str: str, n_qubits: int) -> SparsePauliOp:
    """Convert an observable string such as 'Z0' or 'Z0Z1' to a SparsePauliOp.

    Why:
    Human-readable names like 'Z0Z1' list qubit indices explicitly, whereas
    Qiskit's Pauli string for 4 qubits puts qubit 0 at the rightmost position
    (e.g., 'Z0' -> 'IIIZ', 'Z0Z1' -> 'IIZZ'). Mapping ``qubit_idx`` to string
    position ``n_qubits - 1 - qubit_idx`` guarantees exact alignment with
    circuit qubit indices.
    """
    if n_qubits <= 0:
        raise ValueError(f"n_qubits must be positive, got {n_qubits}.")
    if not isinstance(obs_str, str) or not obs_str.strip():
        raise ValueError(f"Observable must be a non-empty string, got {obs_str!r}.")

    matches = list(_TOKEN_RE.finditer(obs_str))
    reconstructed = "".join(m.group(0) for m in matches)
    if not matches or reconstructed != obs_str:
        raise ValueError(
            f"Invalid observable string {obs_str!r}. Expected terms like 'Z0' or 'Z0Z1'."
        )

    pauli_chars = ["I"] * n_qubits
    seen_qubits: set[int] = set()

    for match in matches:
        pauli_op = match.group(1)
        qubit_idx = int(match.group(2))
        if qubit_idx < 0 or qubit_idx >= n_qubits:
            raise ValueError(
                f"Qubit index {qubit_idx} in {obs_str!r} is out of bounds for "
                f"n_qubits={n_qubits}."
            )
        if qubit_idx in seen_qubits:
            raise ValueError(
                f"Qubit index {qubit_idx} appears multiple times in {obs_str!r}."
            )
        seen_qubits.add(qubit_idx)

        # Qiskit convention: rightmost character (index n_qubits - 1) is qubit 0.
        pauli_chars[n_qubits - 1 - qubit_idx] = pauli_op

    pauli_label = "".join(pauli_chars)
    return SparsePauliOp.from_list([(pauli_label, 1.0)])

