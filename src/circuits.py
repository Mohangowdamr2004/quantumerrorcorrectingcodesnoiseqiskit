"""Random parameterized quantum circuit generator for error-mitigation datasets.

Why this module exists:
To train an ML model that predicts ideal expectation values from noisy ones,
we need a diverse family of circuits whose depth (and therefore accumulated
gate noise) varies smoothly. Each circuit uses hardware-friendly native-like
gates (RY, RZ rotations plus a linear chain of CX entanglers).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit


def random_circuit(
    n_qubits: int,
    depth: int,
    rng: np.random.Generator,
    clifford: bool = False,
) -> QuantumCircuit:
    """Build a random layered quantum circuit of a given depth.

    Definition of one layer (depth = number of layers):
    1. Apply an RY rotation and an RZ rotation to every qubit.
       - If ``clifford=False``, angles are drawn uniformly from [0, 2*pi).
       - If ``clifford=True``, angles are drawn from {0, pi/2, pi, 3*pi/2},
         making every gate a Clifford operation (useful when testing
         Clifford-only training regimes).
    2. Apply a linear chain of CX (CNOT) gates on adjacent pairs (q, q+1)
       for q = 0, ..., n_qubits - 2 to create entanglement across qubits.

    Why: Alternating single-qubit rotations with nearest-neighbor CX chains
    is standard in NISQ hardware benchmarks because 2-qubit CX gates typically
    have ~10x higher error than 1-qubit rotations, so increasing depth cleanly
    increases circuit noise.
    """
    if n_qubits <= 0:
        raise ValueError(f"n_qubits must be positive, got {n_qubits}.")
    if depth <= 0:
        raise ValueError(f"depth must be positive, got {depth}.")

    circuit = QuantumCircuit(n_qubits)

    for _ in range(depth):
        if clifford:
            # Multiples of pi/2 keep all single-qubit gates in the Clifford group.
            ry_angles = rng.integers(0, 4, size=n_qubits) * (np.pi / 2.0)
            rz_angles = rng.integers(0, 4, size=n_qubits) * (np.pi / 2.0)
        else:
            ry_angles = rng.uniform(0.0, 2.0 * np.pi, size=n_qubits)
            rz_angles = rng.uniform(0.0, 2.0 * np.pi, size=n_qubits)

        for q in range(n_qubits):
            circuit.ry(float(ry_angles[q]), q)
            circuit.rz(float(rz_angles[q]), q)

        for q in range(n_qubits - 1):
            circuit.cx(q, q + 1)

    return circuit

