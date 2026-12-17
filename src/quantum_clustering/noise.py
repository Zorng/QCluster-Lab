"""Explicit gate and measurement noise for logical QAOA simulation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Sequence

import numpy as np
import pennylane as qml
from numpy.typing import NDArray

MAX_GATE_NOISE_QUBITS = 8
GATE_NOISE_BASIS = ("Hadamard", "RZ", "RX", "CNOT")
ZNE_SCALES = (1, 3, 5)


def _probability(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a probability in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class GateNoise:
    """Independent one-wire Pauli depolarization immediately after each gate."""

    after_one_qubit: float
    per_wire_after_two_qubit: float
    source: str | None = None

    def __post_init__(self) -> None:
        for name in ("after_one_qubit", "per_wire_after_two_qubit"):
            object.__setattr__(self, name, _probability(getattr(self, name), name))
        if self.source is not None and (not isinstance(self.source, str) or not self.source.strip()):
            raise ValueError("gate noise source must be a nonempty description")

    def apply(self, wires: Sequence[int]) -> None:
        probability = self.after_one_qubit if len(wires) == 1 else self.per_wire_after_two_qubit
        if probability:
            for wire in wires:
                qml.DepolarizingChannel(probability, wires=wire)


def queue_executed_gate(gate, wires: Sequence[int], *, angle: float | None = None,
                        scale: int = 1, noise: GateNoise | None = None) -> None:
    """Queue G(G†G)^k for one gate in the executed basis, with noise after each copy.

    Hadamard and CNOT are self-inverse. RX and RZ invert by changing the angle sign.
    """
    for occurrence in range(scale):
        if angle is None:
            gate(wires=wires)
        else:
            gate(-angle if occurrence % 2 else angle, wires=wires)
        if noise is not None:
            noise.apply(wires)


@dataclass(frozen=True)
class ReadoutError:
    """Conditional misassignment probabilities on one measured wire."""

    p_meas0_prep1: float
    p_meas1_prep0: float

    def __post_init__(self) -> None:
        for name in ("p_meas0_prep1", "p_meas1_prep0"):
            object.__setattr__(self, name, _probability(getattr(self, name), name))


@dataclass(frozen=True)
class QAOANoise:
    """Gate and readout effects can be enabled independently or together."""

    gate: GateNoise | None = None
    readout: tuple[ReadoutError, ...] = ()
    readout_source: str | None = None

    def __post_init__(self) -> None:
        if self.gate is not None and not isinstance(self.gate, GateNoise):
            raise TypeError("gate must be a GateNoise")
        object.__setattr__(self, "readout", tuple(self.readout))
        if not all(isinstance(row, ReadoutError) for row in self.readout):
            raise TypeError("readout must contain ReadoutError entries")
        if self.gate is None and not self.readout:
            raise ValueError("configure at least one gate or readout noise model")
        if self.readout_source is not None and (
            not self.readout or not isinstance(self.readout_source, str) or not self.readout_source.strip()
        ):
            raise ValueError("readout_source needs readout probabilities and a nonempty description")

    @property
    def backend(self) -> str:
        return "default.mixed" if self.gate is not None else "default.qubit"

    def validate_wires(self, n: int) -> None:
        if self.gate is not None and n > MAX_GATE_NOISE_QUBITS:
            raise ValueError(f"gate-noise density-matrix simulation supports at most {MAX_GATE_NOISE_QUBITS} qubits")
        if self.readout and len(self.readout) != n:
            raise ValueError("readout needs one row per wire in display order")

    def apply_readout(self, probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply independent assignment matrices with rows=observed, columns=true."""
        if not self.readout:
            return probabilities
        distribution = probabilities.reshape((2,) * len(self.readout))
        for wire, row in enumerate(self.readout):
            flip_one, flip_zero = row.p_meas0_prep1, row.p_meas1_prep0
            if flip_one or flip_zero:
                matrix = np.array([[1 - flip_zero, flip_one], [flip_zero, 1 - flip_one]])
                axis_first = np.moveaxis(distribution, wire, 0)
                distribution = np.moveaxis(np.tensordot(matrix, axis_first, axes=1), 0, wire)
        return distribution.reshape(-1)

    def to_dict(self) -> dict:
        gate = None if self.gate is None else {
            "channel": "independent_one_qubit_pauli_depolarization",
            "placement": "after_each_executed_gate_on_its_wires",
            "after_one_qubit": self.gate.after_one_qubit,
            "per_wire_after_two_qubit": self.gate.per_wire_after_two_qubit,
            "source": self.gate.source,
        }
        readout = None if not self.readout else {
            "channel": "independent_asymmetric_assignment",
            "placement": "after_circuit_before_sampling",
            "source": self.readout_source,
            "wires": [
                {"wire": wire, "p_meas0_prep1": row.p_meas0_prep1, "p_meas1_prep0": row.p_meas1_prep0}
                for wire, row in enumerate(self.readout)
            ],
        }
        return {"gate": gate, "readout": readout}
