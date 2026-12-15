"""Circuit-level Qiskit Aer benchmark for small stabilizer codes."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    amplitude_damping_error,
    depolarizing_error,
    pauli_error,
)

from src.qec_codes import QECCode, logical_codewords, logical_pauli, syndrome_decoder

NOISE_CHANNELS = (
    "bit_flip",
    "phase_flip",
    "depolarizing",
    "amplitude_damping",
    "readout",
)

_ONE_QUBIT_GATES = [
    "h", "x", "y", "z", "s", "sdg", "sx", "rz", "ry", "u", "u1", "u2", "u3", "id"
]
_TWO_QUBIT_GATES = ["cx", "cz"]


def build_qec_noise_model(channel: str, probability: float) -> NoiseModel:
    """Create a gate or measurement noise model for one benchmark channel."""
    if channel not in NOISE_CHANNELS:
        raise ValueError(f"Unknown noise channel {channel!r}; choose from {NOISE_CHANNELS}.")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Noise probability must be in [0, 1], got {probability}.")

    model = NoiseModel()
    if channel == "readout":
        error = ReadoutError(
            [[1.0 - probability, probability], [probability, 1.0 - probability]]
        )
        model.add_all_qubit_readout_error(error)
        return model

    if channel == "bit_flip":
        one_qubit = pauli_error([("X", probability), ("I", 1.0 - probability)])
        two_qubit = one_qubit.tensor(one_qubit)
    elif channel == "phase_flip":
        one_qubit = pauli_error([("Z", probability), ("I", 1.0 - probability)])
        two_qubit = one_qubit.tensor(one_qubit)
    elif channel == "amplitude_damping":
        one_qubit = amplitude_damping_error(probability)
        two_qubit = one_qubit.tensor(one_qubit)
    else:
        one_qubit = depolarizing_error(probability, 1)
        two_qubit = depolarizing_error(probability, 2)

    model.add_all_qubit_quantum_error(one_qubit, _ONE_QUBIT_GATES)
    model.add_all_qubit_quantum_error(two_qubit, _TWO_QUBIT_GATES)
    return model


def _apply_measurement_basis(circuit: QuantumCircuit, qubit: Any, pauli: str) -> None:
    """Rotate a requested Pauli measurement into the computational basis."""
    if pauli == "X":
        circuit.h(qubit)
    elif pauli == "Y":
        circuit.sdg(qubit)
        circuit.h(qubit)


def _undo_measurement_basis(circuit: QuantumCircuit, qubit: Any, pauli: str) -> None:
    if pauli == "X":
        circuit.h(qubit)
    elif pauli == "Y":
        circuit.h(qubit)
        circuit.s(qubit)


def _measure_stabilizer(
    circuit: QuantumCircuit,
    data: QuantumRegister,
    ancilla: Any,
    classical_bit: Any,
    stabilizer: str,
) -> None:
    """Measure a Pauli stabilizer into an ancilla without measuring data."""
    active: list[tuple[int, str]] = []
    for qubit, pauli in enumerate(stabilizer):
        if pauli == "I":
            continue
        _apply_measurement_basis(circuit, data[qubit], pauli)
        active.append((qubit, pauli))

    for qubit, _ in active:
        circuit.cx(data[qubit], ancilla)
    for qubit, pauli in reversed(active):
        _undo_measurement_basis(circuit, data[qubit], pauli)
    circuit.measure(ancilla, classical_bit)


def _build_circuit(
    code: QECCode,
    channel: str,
    probability: float,
    logical_measurement: str,
    bell_reference: bool,
    reference_pauli: str | None = None,
) -> QuantumCircuit:
    """Prepare a logical input, correct one syndrome round, and measure it."""
    n = code.data_qubits
    syndrome_size = len(code.stabilizers)
    data = QuantumRegister(n, "data")
    reference = QuantumRegister(1, "reference") if bell_reference else None
    ancillas = QuantumRegister(syndrome_size, "ancilla")
    syndrome_bits = ClassicalRegister(syndrome_size, "syndrome")
    readout_size = n + int(bell_reference)
    readout_bits = ClassicalRegister(readout_size, "readout")
    registers = [data]
    if reference is not None:
        registers.append(reference)
    registers.extend((ancillas, syndrome_bits, readout_bits))
    circuit = QuantumCircuit(*registers)

    zero, one = logical_codewords(code)
    preparation_qubits = list(data)
    if bell_reference:
        state = np.zeros(1 << (n + 1), dtype=np.complex128)
        state[: 1 << n] = zero / math.sqrt(2.0)
        state[1 << n :] = one / math.sqrt(2.0)
        preparation_qubits.append(reference[0])
        circuit.initialize(state, preparation_qubits)
    else:
        circuit.initialize(zero, preparation_qubits)

    for index, stabilizer in enumerate(code.stabilizers):
        _measure_stabilizer(
            circuit,
            data,
            ancillas[index],
            syndrome_bits[index],
            stabilizer,
        )

    for syndrome, correction in syndrome_decoder(code).items():
        if correction is None:
            continue
        syndrome_value = sum(bit << index for index, bit in enumerate(syndrome))
        qubit, pauli = correction
        with circuit.if_test((syndrome_bits, syndrome_value)):
            getattr(circuit, pauli.lower())(data[qubit])

    physical_label, phase = logical_pauli(code, logical_measurement)
    for qubit, pauli in enumerate(physical_label):
        if pauli != "I":
            _apply_measurement_basis(circuit, data[qubit], pauli)

    if bell_reference:
        if reference_pauli not in ("X", "Y", "Z"):
            raise ValueError("A Bell-reference measurement requires X, Y, or Z.")
        _apply_measurement_basis(circuit, reference[0], reference_pauli)

    for qubit in range(n):
        circuit.measure(data[qubit], readout_bits[qubit])
    if bell_reference:
        circuit.measure(reference[0], readout_bits[n])
    circuit.metadata = {
        "logical_phase": phase,
        "logical_label": physical_label,
        "bell_reference": bell_reference,
        "reference_pauli": reference_pauli,
        "channel": channel,
        "probability": probability,
    }
    return circuit


def _run_counts(
    simulator: AerSimulator,
    circuit: QuantumCircuit,
    shots: int,
    seed: int,
) -> tuple[dict[str, int], QuantumCircuit]:
    compiled = transpile(circuit, simulator, optimization_level=0)
    result = simulator.run(compiled, shots=shots, seed_simulator=seed).result()
    return result.get_counts(), compiled


def _count_gates(circuit: QuantumCircuit) -> int:
    count = 0
    excluded = {"measure", "barrier", "reset"}
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name == "if_else":
            for block in operation.blocks:
                count += _count_gates(block)
        elif operation.name not in excluded:
            count += 1
    return count


def _logical_parity_counts(
    counts: dict[str, int],
    syndrome_size: int,
    data_label: str,
    include_reference: bool,
    phase: int,
) -> tuple[int, int]:
    """Return weighted positive and negative outcomes for the measured operator."""
    positive = 0
    negative = 0
    for key, count in counts.items():
        bits = int(key.replace(" ", ""), 2)
        readout = bits >> syndrome_size
        parity = 0
        for qubit, pauli in enumerate(data_label):
            if pauli != "I":
                parity ^= (readout >> qubit) & 1
        if include_reference:
            parity ^= (readout >> len(data_label)) & 1
        eigenvalue = phase * (-1 if parity else 1)
        if eigenvalue > 0:
            positive += count
        else:
            negative += count
    return positive, negative


def _wilson_interval(errors: int, shots: int, z_score: float = 1.96) -> tuple[float, float]:
    if shots <= 0:
        raise ValueError("shots must be positive.")
    estimate = errors / shots
    denominator = 1.0 + z_score**2 / shots
    center = (estimate + z_score**2 / (2.0 * shots)) / denominator
    half_width = (
        z_score
        * math.sqrt(estimate * (1.0 - estimate) / shots + z_score**2 / (4.0 * shots**2))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def run_configuration(
    code: QECCode,
    channel: str,
    probability: float,
    shots: int = 1024,
    fidelity_shots: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Run LER and Bell-fidelity measurements for one code/noise configuration."""
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}.")
    if fidelity_shots <= 0:
        raise ValueError(f"fidelity_shots must be positive, got {fidelity_shots}.")
    noise_model = build_qec_noise_model(channel, probability)
    simulator = AerSimulator(
        method="matrix_product_state",
        noise_model=noise_model,
        max_parallel_threads=1,
    )
    started = time.perf_counter()
    syndrome_size = len(code.stabilizers)

    ler_circuit = _build_circuit(
        code=code,
        channel=channel,
        probability=probability,
        logical_measurement="Z",
        bell_reference=False,
    )
    ler_counts, compiled = _run_counts(simulator, ler_circuit, shots, seed)
    positive, _ = _logical_parity_counts(
        ler_counts,
        syndrome_size,
        compiled.metadata["logical_label"],
        include_reference=False,
        phase=int(compiled.metadata["logical_phase"]),
    )
    errors = shots - positive
    ler = errors / shots
    ler_ci_low, ler_ci_high = _wilson_interval(errors, shots)

    correlations: dict[str, float] = {}
    correlation_ses: dict[str, float] = {}
    for offset, pauli in enumerate(("X", "Y", "Z"), start=1):
        data_label, phase = logical_pauli(code, pauli)
        bell_circuit = _build_circuit(
            code=code,
            channel=channel,
            probability=probability,
            logical_measurement=pauli,
            bell_reference=True,
            reference_pauli=pauli,
        )
        bell_counts, _ = _run_counts(
            simulator,
            bell_circuit,
            fidelity_shots,
            seed + offset,
        )
        positive, negative = _logical_parity_counts(
            bell_counts,
            syndrome_size,
            data_label,
            include_reference=True,
            phase=phase,
        )
        correlation = (positive - negative) / fidelity_shots
        correlations[pauli] = correlation
        correlation_ses[pauli] = math.sqrt(
            max(0.0, 1.0 - correlation**2) / fidelity_shots
        )

    fidelity = (1.0 + correlations["X"] - correlations["Y"] + correlations["Z"]) / 4.0
    fidelity_se = 0.25 * math.sqrt(sum(value**2 for value in correlation_ses.values()))
    elapsed = time.perf_counter() - started

    return {
        "code": code.key,
        "code_name": code.name,
        "noise": channel,
        "probability": float(probability),
        "shots": int(shots),
        "fidelity_shots": int(fidelity_shots),
        "seed": int(seed),
        "data_qubits": code.data_qubits,
        "ancillas": code.ancillas,
        "total_qubits": code.data_qubits + code.ancillas,
        "bell_test_qubits": code.data_qubits + code.ancillas + 1,
        "stabilizer_checks": syndrome_size,
        "depth": int(compiled.depth()),
        "gates": _count_gates(compiled),
        "logical_error_rate": float(ler),
        "ler_standard_error": math.sqrt(ler * (1.0 - ler) / shots),
        "ler_ci_low": ler_ci_low,
        "ler_ci_high": ler_ci_high,
        "bell_fidelity": float(np.clip(fidelity, 0.0, 1.0)),
        "fidelity_standard_error": float(fidelity_se),
        "xx_correlation": correlations["X"],
        "yy_correlation": correlations["Y"],
        "zz_correlation": correlations["Z"],
        "runtime_seconds": float(elapsed),
    }
