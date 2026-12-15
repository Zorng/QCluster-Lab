"""QAOA circuit, expected-cost callback, and measured-assignment decoding (Issue #16).

The cost is Issue #15's ``IsingHamiltonian`` ``H_C`` for the similarity-cut objective.
For ``p`` layers and shared parameters ``(gamma_0, beta_0, ..., gamma_{p-1}, beta_{p-1})``::

    |psi(theta)> = U_B(beta_{p-1}) U_C(gamma_{p-1}) ... U_B(beta_0) U_C(gamma_0) |+>^n
    U_C(gamma) = exp(-i gamma H_C)          U_B(beta) = exp(-i beta sum_i X_i)

Because every term of ``H_C`` is diagonal and they commute, ``U_C`` is exactly a product
of standard rotations, with the constant dropped as a global phase:

* ``h_i Z_i``          -> ``RZ(2 gamma h_i)`` on wire ``i``  (``RZ(t) = exp(-i t Z / 2)``)
* ``J_ij Z_i Z_j``     -> ``IsingZZ(2 gamma J_ij)`` on ``(i, j)``  (``exp(-i t ZZ / 2)``)
* mixer               -> ``RX(2 beta)`` on every wire  (``RX(t) = exp(-i t X / 2)``)

The minimized quantity is ``<psi|H_C|psi>`` **with** the constant, so it equals the
expected original cost ``E[C(x)]`` over measured assignments.

Conventions (shared with Issue #15):

* Wire ``i`` is graph vertex ``i`` and ``sample_ids[i]``. PennyLane's probability vector
  index ``k`` lists wire 0 as the most significant bit, which is the display convention:
  ``format(k, f"0{n}b")`` is the assignment string. A test checks this.
* Finite-shot estimates draw computational-basis outcomes from the simulator's
  distribution with a seeded NumPy generator, after any configured readout errors.
* An assignment's reported cost is recomputed from the original definition, separately
  from the expected cost. See ``decode_counts`` for the selection policy.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import pennylane as qml
from numpy.typing import NDArray

from .data import EvaluationLabels, FeatureData
from .experiments import RunTracker, prepare_representation, run_experiment
from .graphs import GraphConfig, build_similarity_graph
from .interfaces import (
    ObjectiveEvaluation, ObjectiveFailure, ObjectiveSpec, OptimizationBudget, ResourceUsage, RunRecord, SolverResult,
    WeightedGraph, _json_copy, validate_representation,
)
from .noise import GATE_NOISE_BASIS, ZNE_SCALES, GateNoise, QAOANoise, queue_executed_gate
from .objective import (
    EXACT_MAX_VERTICES, TIE_TOLERANCE, IsingHamiltonian, is_valid_partition, objective_configuration,
    original_cost, to_ising,
)
from .optimizers import OptimizationProblem, OptimizerConfig, OptimizerRun, pauli_rotation_gradient, run_optimizer

if TYPE_CHECKING:
    from .evaluation import EvaluationSpace

QAOA_VERSION = 1
SELECTION_POLICY = "lowest_cost_two_group_sampled_partition"


def _int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _seed(value: Any) -> int:
    value = _int(value, "seed", 0)
    if value >= 2 ** 32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return value


def parameter_names(p: int) -> tuple[str, ...]:
    """Shared-parameter order: ``gamma_0, beta_0, gamma_1, beta_1, ...`` (layer by layer)."""
    p = _int(p, "p", 1)
    return tuple(name for layer in range(p) for name in (f"gamma_{layer}", f"beta_{layer}"))


# --------------------------------------------------------------------------- circuit

@dataclass(frozen=True)
class QAOACircuit:
    """Gate list of a depth-``p`` QAOA circuit for a diagonal Ising cost.

    ``gate_angles = parameter_map @ theta`` gives every rotation angle, in gate order.
    Gates with an exactly zero coefficient are omitted.
    """

    hamiltonian: IsingHamiltonian
    p: int
    gate_types: tuple[str, ...] = field(init=False)
    gate_wires: tuple[tuple[int, ...], ...] = field(init=False)
    gate_layers: tuple[int, ...] = field(init=False)
    parameter_map: NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.hamiltonian, IsingHamiltonian):
            raise TypeError("hamiltonian must be an IsingHamiltonian")
        p = _int(self.p, "p", 1)
        terms = self.hamiltonian.terms()
        types, wires, layers, rows = [], [], [], []
        for layer in range(p):
            for term_wires, coefficient in terms:
                row = np.zeros(2 * p)
                row[2 * layer] = 2 * coefficient
                types.append("RZ" if len(term_wires) == 1 else "RZZ")
                wires.append(term_wires)
                layers.append(layer)
                rows.append(row)
            for wire in range(self.hamiltonian.n):
                row = np.zeros(2 * p)
                row[2 * layer + 1] = 2.0
                types.append("RX")
                wires.append((wire,))
                layers.append(layer)
                rows.append(row)
        mapping = np.array(rows, dtype=np.float64)
        mapping.setflags(write=False)
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "gate_types", tuple(types))
        object.__setattr__(self, "gate_wires", tuple(wires))
        object.__setattr__(self, "gate_layers", tuple(layers))
        object.__setattr__(self, "parameter_map", mapping)

    @property
    def n(self) -> int:
        return self.hamiltonian.n

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return parameter_names(self.p)

    @property
    def gate_names(self) -> tuple[str, ...]:
        """Expanded gate-angle names, e.g. ``l0_RZZ_0_1`` and ``l0_RX_2``."""
        return tuple(f"l{layer}_{kind}_{'_'.join(map(str, w))}"
                     for kind, w, layer in zip(self.gate_types, self.gate_wires, self.gate_layers))

    def gate_angles(self, theta: NDArray[Any]) -> NDArray[np.float64]:
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (2 * self.p,) or not np.isfinite(theta).all():
            raise ValueError(f"theta must be a finite vector of length {2 * self.p}")
        return self.parameter_map @ theta

    def apply(self, gate_angles: Sequence[float], gate_noise: GateNoise | None = None, *,
              fold_scale: int | None = None) -> None:
        """Queue operations. An explicit fold scale selects the decomposed basis."""
        if fold_scale is not None and (type(fold_scale) is not int or fold_scale not in ZNE_SCALES):
            raise ValueError(f"fold_scale must be one of {ZNE_SCALES}")
        scale = 1 if fold_scale is None else fold_scale
        decompose = gate_noise is not None or fold_scale is not None
        for wire in range(self.n):
            queue_executed_gate(qml.Hadamard, (wire,), scale=scale, noise=gate_noise)
        for kind, wires, angle in zip(self.gate_types, self.gate_wires, gate_angles):
            if kind == "RZZ" and decompose:
                queue_executed_gate(qml.CNOT, wires, scale=scale, noise=gate_noise)
                queue_executed_gate(qml.RZ, (wires[1],), angle=angle, scale=scale, noise=gate_noise)
                queue_executed_gate(qml.CNOT, wires, scale=scale, noise=gate_noise)
            elif kind == "RZZ":
                qml.IsingZZ(angle, wires=list(wires))
            else:
                gate = qml.RZ if kind == "RZ" else qml.RX
                queue_executed_gate(gate, wires, angle=angle, scale=scale, noise=gate_noise)

    def resources(self) -> dict[str, Any]:
        """Logical (uncompiled) counts. Compiled depth and gate counts are backend-specific."""
        counts = Counter(self.gate_types)
        return {"qubits": self.n, "layers": self.p, "shared_parameters": 2 * self.p,
                "hadamard": self.n, "rzz_per_layer": counts["RZZ"] // self.p,
                "rz_per_layer": counts["RZ"] // self.p, "rx_per_layer": self.n,
                "two_qubit_gates": counts["RZZ"], "single_qubit_gates": self.n + counts["RZ"] + counts["RX"],
                "parametrized_gates": len(self.gate_types), "measurement": "computational basis, all wires",
                "compiled": False}

    def to_dict(self) -> dict[str, Any]:
        return {"qaoa_version": QAOA_VERSION, "p": self.p, "parameter_names": list(self.parameter_names),
                "initial_state": "|+>^n (Hadamard on every wire)",
                "cost_unitary": "exp(-i gamma H_C): RZ(2 gamma h_i), IsingZZ(2 gamma J_ij); constant dropped as global phase",
                "mixer_unitary": "exp(-i beta sum_i X_i): RX(2 beta) on every wire",
                "layer_order": "U_C(gamma_l) then U_B(beta_l), l = 0..p-1",
                "wire_order": "wire i = vertex i; probability index k displays as format(k, '0nb')",
                "resources": self.resources()}


def build_circuit(hamiltonian: IsingHamiltonian, p: int = 1) -> QAOACircuit:
    return QAOACircuit(hamiltonian, p)


def circuit_probabilities(circuit: QAOACircuit, theta: NDArray[Any], device: Any = None) -> NDArray[np.float64]:
    """Output distribution of ``circuit`` at shared parameters, in display order."""
    _check_size(circuit.n)
    angles = circuit.gate_angles(theta)
    device = device if device is not None else qml.device("default.qubit", wires=circuit.n)

    @qml.qnode(device)
    def run():
        circuit.apply(angles)
        return qml.probs(wires=range(circuit.n))

    probs = np.clip(np.asarray(run(), dtype=np.float64), 0.0, None)
    return probs / probs.sum()


# --------------------------------------------------------------------------- objective callback

def _check_size(n: int) -> None:
    if n > EXACT_MAX_VERTICES:
        raise ValueError(f"statevector QAOA here supports at most {EXACT_MAX_VERTICES} qubits")


def _check_noise(noise: QAOANoise | None, n: int) -> None:
    if noise is not None:
        if not isinstance(noise, QAOANoise):
            raise TypeError("noise must be a QAOANoise")
        noise.validate_wires(n)


def _execution_metadata(n: int, noise: QAOANoise | None,
                        statevector_backend: str = "default.qubit") -> dict[str, Any]:
    gate_noise = noise is not None and noise.gate is not None
    backend = "default.mixed" if gate_noise else statevector_backend
    return {
        "mode": "simulation", "hardware": False, "qubits": n,
        "backend": f"pennylane {qml.__version__} {backend}",
        "noise": None if noise is None else noise.to_dict(),
        "gate_basis": list(GATE_NOISE_BASIS) if gate_noise else ["Hadamard", "RZ", "RX", "IsingZZ"],
        "decomposition": "IsingZZ to CNOT-RZ-CNOT" if gate_noise else None,
        "compiled": False,
        "final_sampling": "seeded NumPy draws from simulator probabilities after any configured readout errors",
    }


def _expectation_fields(expectation: float, noise: QAOANoise | None) -> dict[str, Any]:
    return {
        "ideal_expected_cost": expectation if noise is None else None,
        "ideal_expected_cost_note": (
            "statevector expectation from the same execution used for final sampling" if noise is None
            else "unavailable for this noise-configured execution"
        ),
        "exact_probability_expectation": {
            "value": expectation, "distribution": "ideal" if noise is None else "noise_configured",
            "additional_circuit_executions": 0, "additional_shots": 0,
        },
    }


class QAOAObjective:
    """``ObjectiveCallback`` returning the expected original cost at shared angles.

    ``shots=0`` returns the exact expectation from the configured output distribution.
    ``shots > 0`` returns the sample mean of the costs of ``shots`` measured
    assignments. Each call reports one objective evaluation, one circuit execution and
    its shots. Create a fresh instance for each independent run: the sampling generator
    is stateful. Explicit noise selects the simulator and uses the same channel
    placement for shared and expanded gate angles.
    """

    def __init__(self, graph: WeightedGraph, penalty: float, *, p: int = 1, shots: int = 0,
                 seed: int = 0, device: Any = None, noise: QAOANoise | None = None,
                 statevector_backend: str = "default.qubit") -> None:
        if not isinstance(graph, WeightedGraph):
            raise TypeError("graph must be a WeightedGraph")
        self.graph = graph
        self.hamiltonian = to_ising(graph, penalty)
        _check_size(self.hamiltonian.n)
        self.penalty = float(penalty)
        self.circuit = build_circuit(self.hamiltonian, p)
        self.shots = _int(shots, "shots", 0)
        self.seed = _seed(seed)
        self.rng = np.random.default_rng(self.seed)
        n = self.hamiltonian.n
        _check_noise(noise, n)
        if noise is not None and device is not None:
            raise ValueError("explicit noise selects the simulator; omit device")
        self.noise = noise
        self.costs = self.hamiltonian.diagonal()
        backend = "default.mixed" if noise is not None and noise.gate is not None else statevector_backend
        self.device = device if device is not None else qml.device(backend, wires=n)
        gate_noise = None if noise is None else noise.gate

        def circuit(angles):
            self.circuit.apply(angles, gate_noise)
            return qml.probs(wires=range(n))

        self._qnode = qml.QNode(circuit, self.device)
        config = {"objective": objective_configuration(self.penalty), "circuit": self.circuit.to_dict(),
                  "estimator": "exact_expectation" if self.shots == 0 else "sample_mean_of_measured_costs",
                  "shots": self.shots, "sampling_seed": self.seed, "device": self.device.name,
                  "noise": None if noise is None else noise.to_dict(),
                  "raw_value": "expected original cost E[C(x)], constant included"}
        self.spec = ObjectiveSpec("qaoa_expected_similarity_cut_cost", self.circuit.parameter_names,
                                  "minimize", config)
        self.expanded_spec = ObjectiveSpec("qaoa_expected_similarity_cut_cost_gate_angles",
                                           self.circuit.gate_names, "minimize", config)
        self.usage = ResourceUsage(objective_evaluations=1, circuit_executions=1, shots=self.shots)

    @property
    def n(self) -> int:
        return self.hamiltonian.n

    def probabilities_at(self, gate_angles: NDArray[Any]) -> NDArray[np.float64]:
        """Output distribution in display order (index ``k`` <-> ``format(k, '0nb')``)."""
        angles = self.expanded_spec.validate_parameters(gate_angles)
        probs = np.asarray(self._qnode(angles), dtype=np.float64)
        probs = np.clip(probs, 0.0, None)
        if self.noise is not None:
            probs = self.noise.apply_readout(probs)
        return probs / probs.sum()

    def probabilities(self, theta: NDArray[Any]) -> NDArray[np.float64]:
        return self.probabilities_at(self.circuit.gate_angles(self.spec.validate_parameters(theta)))

    def exact_expectation(self, theta: NDArray[Any]) -> float:
        """Calculate the exact simulator expectation. This call executes a circuit."""
        return float(self.probabilities(theta) @ self.costs)

    def sample(self, probabilities: NDArray[np.float64], shots: int,
               rng: np.random.Generator | None = None) -> NDArray[np.int64]:
        """Measured basis indices (display order) drawn from ``probabilities``."""
        shots = _int(shots, "shots", 1)
        return (rng or self.rng).choice(len(probabilities), size=shots, p=probabilities)

    def _estimate(self, probabilities: NDArray[np.float64]) -> float:
        if self.shots == 0:
            return float(probabilities @ self.costs)
        return float(self.costs[self.sample(probabilities, self.shots)].mean())

    def expanded_objective(self, gate_angles: NDArray[Any]) -> ObjectiveEvaluation:
        raw = self._estimate(self.probabilities_at(gate_angles))
        return ObjectiveEvaluation(raw, self.expanded_spec.to_loss(raw), self.usage)

    def __call__(self, parameters: NDArray[Any]) -> ObjectiveEvaluation:
        raw = self._estimate(self.probabilities(parameters))
        return ObjectiveEvaluation(raw, self.spec.to_loss(raw), self.usage)

    def problem(self) -> OptimizationProblem:
        """Problem for Issue #23's adapters, with a gate-wise parameter-shift gradient route."""
        gradient = pauli_rotation_gradient(
            self.expanded_objective, self.expanded_spec, self.usage,
            parameter_map=np.asarray(self.circuit.parameter_map), gate_types=self.circuit.gate_types)
        return OptimizationProblem(self, self.spec, self.usage, gradient, {
            "kind": "qaoa_similarity_cut", "qaoa_version": QAOA_VERSION, "device": self.device.name,
            "mode": "exact_expectation" if self.shots == 0 else "finite_shots",
            "shots_per_circuit": self.shots, "sampling_seed": self.seed,
            "execution_unit": "one PennyLane circuit execution returning computational-basis probabilities",
            "circuit_resources": self.circuit.resources(),
            "noise": None if self.noise is None else self.noise.to_dict()})


# --------------------------------------------------------------------------- decoding

def _complement(bits: str) -> str:
    return bits.translate(str.maketrans("01", "10"))


def canonical_partition(bits: str) -> str:
    """Label-swap representative: the string and its complement name the same partition."""
    return min(bits, _complement(bits))


@dataclass(frozen=True)
class SampledPartition:
    """One partition seen in the samples; ``count`` merges a string and its complement."""

    bitstring: str
    count: int
    cost: float
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Decoding:
    """Result of the measurement/selection policy for one batch of final samples.

    ``selected`` is the lowest-cost sampled two-group partition (``None`` if none was
    sampled). ``sampled_mean_cost`` estimates the expected cost; it is not the cost of
    any one assignment. ``most_frequent`` is reported for contrast only.
    """

    shots: int
    partitions: tuple[SampledPartition, ...]
    selected: SampledPartition | None
    tied: tuple[str, ...]
    most_frequent: SampledPartition
    sampled_mean_cost: float
    valid_shots: int

    @property
    def status(self) -> str:
        return "two_group_partition_selected" if self.selected else "no_two_group_assignment_sampled"

    def solver_result(self, sample_ids: tuple[str, ...]) -> SolverResult:
        if self.selected is not None:
            chosen, reason = self.selected, None
        else:  # only single-group strings were sampled: report one, marked invalid
            chosen, reason = min(self.partitions, key=lambda s: s.cost), "no_two_group_assignment_sampled"
        return SolverResult(tuple(sample_ids), tuple(int(b) for b in chosen.bitstring), "completed",
                            reason=reason, objective_value=chosen.cost)

    def to_dict(self) -> dict[str, Any]:
        return {"policy": SELECTION_POLICY, "status": self.status, "shots": self.shots,
                "valid_shots": self.valid_shots, "distinct_partitions": len(self.partitions),
                "sampled_mean_cost": self.sampled_mean_cost,
                "selected": None if self.selected is None else self.selected.to_dict(),
                "tied_partitions": list(self.tied), "most_frequent": self.most_frequent.to_dict(),
                "tie_rule": "equal cost (relative tolerance) -> higher merged count -> smaller canonical string",
                "label_swap": "a string and its complement are one partition; counts merged",
                "canonical_string": "the lexicographically smaller of the string and its complement"}


def indices_to_counts(indices: NDArray[Any], n: int) -> dict[str, int]:
    """Basis indices (display order) -> ``{assignment string: count}``."""
    return {format(int(k), f"0{n}b"): int(c) for k, c in zip(*np.unique(indices, return_counts=True))}


def decode_counts(counts: Mapping[str, int], graph: WeightedGraph, penalty: float) -> Decoding:
    """Apply the selection policy to measured assignment counts.

    Costs come from the original definition (Issue #15), not from the circuit.
    Labels are never used. Policy: among sampled partitions with two nonempty groups,
    pick the lowest cost; break ties (``TIE_TOLERANCE``) by higher merged count, then
    by the smaller canonical string. All tied partitions are recorded.
    """
    n = graph.weights.shape[0]
    merged: dict[str, int] = {}
    for bits, count in counts.items():
        if not isinstance(bits, str) or len(bits) != n or set(bits) - {"0", "1"}:
            raise ValueError(f"count keys must be {n}-character 0/1 strings")
        count = _int(count, "count", 0)
        if count:
            key = canonical_partition(bits)
            merged[key] = merged.get(key, 0) + count
    shots = sum(merged.values())
    if shots == 0:
        raise ValueError("no samples to decode")
    keys = sorted(merged)
    costs = np.atleast_1d(original_cost(graph, np.array([[int(b) for b in k] for k in keys]), penalty))
    parts = tuple(SampledPartition(k, merged[k], float(c), is_valid_partition(np.array([int(b) for b in k])))
                  for k, c in zip(keys, costs))
    valid = [s for s in parts if s.valid]
    selected, tied = None, ()
    if valid:
        best = min(s.cost for s in valid)
        ties = [s for s in valid if abs(s.cost - best) <= TIE_TOLERANCE * max(1.0, abs(best))]
        ties.sort(key=lambda s: (-s.count, s.bitstring))
        selected, tied = ties[0], tuple(s.bitstring for s in ties)
    most = min(parts, key=lambda s: (-s.count, s.bitstring))
    mean = float(sum(s.cost * s.count for s in parts) / shots)
    return Decoding(shots, parts, selected, tied, most, mean, sum(s.count for s in valid))


# --------------------------------------------------------------------------- end-to-end run

@dataclass(frozen=True)
class QAOAConfig:
    """Execution settings. ``optimization_shots=0`` uses exact expectations while training."""

    p: int = 1
    penalty: float = 1.0
    optimization_shots: int = 0
    final_shots: int = 1024
    seed: int = 1234

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", _int(self.p, "p", 1))
        object.__setattr__(self, "optimization_shots", _int(self.optimization_shots, "optimization_shots", 0))
        object.__setattr__(self, "final_shots", _int(self.final_shots, "final_shots", 1))
        object.__setattr__(self, "seed", _seed(self.seed))
        objective_configuration(self.penalty)  # validates the penalty
        object.__setattr__(self, "penalty", float(self.penalty))

    def seeds(self) -> dict[str, int]:
        """Independent sampling seeds for optimization and final sampling, derived from ``seed``."""
        a, b = (int(s.generate_state(1)[0]) for s in np.random.SeedSequence(self.seed).spawn(2))
        return {"root": self.seed, "optimization_sampling": a, "final_sampling": b}

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "seeds": self.seeds(), "selection_policy": SELECTION_POLICY}


@dataclass(frozen=True)
class QAOARun:
    """Everything one QAOA attempt produced. Training and final-sampling resources are separate."""

    config: QAOAConfig
    parameters: NDArray[np.float64] | None
    optimizer: OptimizerRun | None
    decoding: Decoding | None
    final_resources: ResourceUsage
    ideal_expected_cost: float | None
    circuit: dict[str, Any]
    solver_result: SolverResult
    exact_probability_expectation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"config": self.config.to_dict(), "circuit": self.circuit,
                "parameters": None if self.parameters is None else self.parameters.tolist(),
                "optimizer": None if self.optimizer is None else self.optimizer.to_dict(),
                "final_sampling": None if self.decoding is None else self.decoding.to_dict(),
                "final_sampling_resources": asdict(self.final_resources),
                "ideal_expected_cost": self.ideal_expected_cost,
                "ideal_expected_cost_note": (
                    "statevector expectation from the final-sampling execution" if self.ideal_expected_cost is not None
                    else "unavailable"
                ),
                "exact_probability_expectation": self.exact_probability_expectation,
                "solver_result": self.solver_result.to_dict()}


def _check_parameter_source(parameters: Any, optimizer: Any, budget: Any, initial_parameters: Any) -> None:
    if (parameters is None) == (optimizer is None):
        raise ValueError("give exactly one of fixed parameters or an optimizer configuration")
    if optimizer is not None:
        if not isinstance(optimizer, OptimizerConfig):
            raise TypeError("optimizer must be an OptimizerConfig")
        if not isinstance(budget, OptimizationBudget) or initial_parameters is None:
            raise ValueError("optimization needs an OptimizationBudget and initial parameters")


def train_qaoa(trainer: QAOAObjective, *, parameters: NDArray[Any] | None = None,
               optimizer: OptimizerConfig | None = None, budget: OptimizationBudget | None = None,
               initial_parameters: NDArray[Any] | None = None,
               ) -> tuple[NDArray[np.float64] | None, OptimizerRun | None, str | None]:
    """Fixed parameters, or one Issue #23 optimizer run. Returns ``(theta, run, failure_reason)``.

    An optimizer that ends with ``status="failed"`` gives no parameters to sample from:
    its last iterate is kept in the run for inspection, not used as an answer.
    """
    _check_parameter_source(parameters, optimizer, budget, initial_parameters)
    if optimizer is None:
        return trainer.spec.validate_parameters(parameters), None, None
    if trainer.noise is not None and trainer.noise.gate is not None:
        raise ValueError("gate-noise experiments require fixed parameters")
    run = run_optimizer(trainer.problem(), initial_parameters, config=optimizer, budget=budget)
    if run.result.status != "completed" or run.result.parameters is None:
        return None, run, f"optimizer_failed: {run.result.termination_reason}"
    return np.array(run.result.parameters, dtype=np.float64), run, None


def sample_and_decode(trainer: QAOAObjective, theta: NDArray[Any], config: QAOAConfig,
                      ) -> tuple[Decoding, ResourceUsage, float]:
    """Fresh final samples at ``theta`` (seeded separately from training), then the selection policy.

    Returns the decoding, resources and exact expectation from the same probability vector.
    """
    probabilities = trainer.probabilities(theta)
    rng = np.random.default_rng(config.seeds()["final_sampling"])
    usage = ResourceUsage(circuit_executions=1)
    try:
        indices = trainer.sample(probabilities, config.final_shots, rng)
        usage = ResourceUsage(circuit_executions=1, shots=config.final_shots)
        decoding = decode_counts(indices_to_counts(indices, trainer.n), trainer.graph, config.penalty)
        expectation = float(probabilities @ trainer.costs)
    except Exception as exc:
        raise ObjectiveFailure(f"{type(exc).__name__}: {exc}", usage) from exc
    return decoding, usage, expectation


def run_qaoa(graph: WeightedGraph, config: QAOAConfig = QAOAConfig(), *,
             parameters: NDArray[Any] | None = None, optimizer: OptimizerConfig | None = None,
             budget: OptimizationBudget | None = None, initial_parameters: NDArray[Any] | None = None,
             device: Any = None, noise: QAOANoise | None = None) -> QAOARun:
    """Fixed parameters (``parameters``) or Issue #23 optimization, then final sampling + decoding.

    Final samples use a fresh generator, so training samples never choose the answer.
    A readout model applies to both training and final sampling. Gate noise is used
    only with fixed parameters.
    """
    if not isinstance(config, QAOAConfig):
        raise TypeError("config must be a QAOAConfig")
    _check_parameter_source(parameters, optimizer, budget, initial_parameters)
    trainer = QAOAObjective(graph, config.penalty, p=config.p, shots=config.optimization_shots,
                            seed=config.seeds()["optimization_sampling"], device=device, noise=noise)
    circuit = trainer.circuit.to_dict()
    if noise is not None:
        circuit["execution"] = _execution_metadata(trainer.n, noise)
    theta, run, failure = train_qaoa(trainer, parameters=parameters, optimizer=optimizer, budget=budget,
                                     initial_parameters=initial_parameters)
    if failure is not None:
        failed = SolverResult(graph.sample_ids, None, "failed", reason=failure)
        return QAOARun(config, None, run, None, ResourceUsage(), None, circuit, failed)
    decoding, final, expectation = sample_and_decode(trainer, theta, config)
    fields = _expectation_fields(expectation, noise)
    return QAOARun(config, theta, run, decoding, final, fields["ideal_expected_cost"], circuit,
                   decoding.solver_result(graph.sample_ids), fields["exact_probability_expectation"])


@dataclass(frozen=True)
class QAOASolver:
    """Issue #10 ``Solver``: ``graph -> SolverResult``. Use ``run`` for the full record."""

    config: QAOAConfig = QAOAConfig()
    parameters: tuple[float, ...] | None = None
    optimizer: OptimizerConfig | None = None
    budget: OptimizationBudget | None = None
    initial_parameters: tuple[float, ...] | None = None

    def run(self, graph: WeightedGraph) -> QAOARun:
        return run_qaoa(graph, self.config,
                        parameters=None if self.parameters is None else np.array(self.parameters),
                        optimizer=self.optimizer, budget=self.budget,
                        initial_parameters=None if self.initial_parameters is None else np.array(self.initial_parameters))

    def __call__(self, graph: WeightedGraph) -> SolverResult:
        return self.run(graph).solver_result


# --------------------------------------------------------------------------- run records

def run_qaoa_experiment(
    features: FeatureData, *, dataset: dict[str, Any], config: QAOAConfig = QAOAConfig(),
    graph_config: GraphConfig | None = None, parameters: NDArray[Any] | None = None,
    optimizer: OptimizerConfig | None = None, budget: OptimizationBudget | None = None,
    initial_parameters: NDArray[Any] | None = None, scaling: str | None = None,
    pca_components: int | None = None, representation_metadata: dict[str, Any] | None = None,
    evaluation_space: EvaluationSpace | None = None, evaluation_labels: EvaluationLabels | None = None,
    project_root: str | Path = ".", output_dir: str | Path | None = None, run_id: str | None = None,
    kind: str = "experiment", shared_setup_seconds: float = 0.,
    noise: QAOANoise | None = None, parameter_source_run_id: str | None = None,
    statevector_backend: str = "default.qubit", record_partition_counts: bool = False,
) -> RunRecord:
    """Record preprocessing -> similarity graph -> QAOA training -> final sampling as one v1 run.

    Mirrors ``run_spectral_experiment``. Stages: ``preprocessing``, ``graph``,
    ``qaoa_training`` (training resources: the optimizer's complete totals, or zero for
    fixed parameters) and ``final_sampling`` (final resources: one circuit and its shots).
    The selected partition, its cost, the sampled mean cost and the most frequent string
    are saved under ``outputs.qaoa``. Inputs outside the simulator limit are rejected
    before execution. Readout noise applies to training callbacks, including shifted
    evaluations, and final sampling. Gate noise requires fixed parameters.
    Evaluation labels never reach the pipeline.
    """
    graph_config = GraphConfig() if graph_config is None else graph_config
    if not isinstance(config, QAOAConfig) or not isinstance(graph_config, GraphConfig):
        raise ValueError("config must be QAOAConfig and graph_config GraphConfig")
    _check_parameter_source(parameters, optimizer, budget, initial_parameters)
    if parameter_source_run_id is not None and (
        parameters is None or not isinstance(parameter_source_run_id, str) or not parameter_source_run_id.strip()
    ):
        raise ValueError("parameter_source_run_id needs fixed parameters and a nonempty run ID")
    names = parameter_names(config.p)
    fixed = None if parameters is None else ObjectiveSpec("qaoa", names).validate_parameters(parameters)
    initial = None if initial_parameters is None else ObjectiveSpec("qaoa", names).validate_parameters(initial_parameters)
    n = len(validate_representation(features).sample_ids)
    if n > EXACT_MAX_VERTICES:
        raise ValueError(f"QAOA uses one qubit per sample: at most {EXACT_MAX_VERTICES} samples, got {n}")
    _check_noise(noise, n)
    if optimizer is not None and noise is not None and noise.gate is not None:
        raise ValueError("gate-noise experiments require fixed parameters")
    if scaling not in (None, "zscore", "range"):
        raise ValueError("scaling must be None, zscore, or range")
    if pca_components is not None and (type(pca_components) is not int or pca_components < 1):
        raise ValueError("pca_components must be a positive integer or None")
    runner = run_experiment
    evaluation_options = {}
    if evaluation_space is not None:
        from .evaluation import run_evaluated_experiment

        runner = run_evaluated_experiment
        evaluation_options = {"evaluation_space": evaluation_space, "evaluation_labels": evaluation_labels}
    elif evaluation_labels is not None:
        raise ValueError("evaluation_labels require a shared evaluation_space")
    metadata = None if representation_metadata is None else _json_copy(representation_metadata)
    seeds = config.seeds()
    configuration = {
        "method": "qaoa_similarity_cut",
        "solver": {"name": "qaoa", "n_clusters": 2, "selection_policy": SELECTION_POLICY},
        "qaoa": config.to_dict(),
        "representation": {"scaling": scaling, "pca_components": pca_components,
                           "fit_population": ("selected_unlabeled_rows" if scaling is not None or pca_components is not None
                                              else "no_new_fit"),
                           "input_metadata": metadata},
        "graph": graph_config.to_dict(),
        "objective": {**objective_configuration(config.penalty), "optimizes_qaoa_objective": True},
        "parameters": {"names": list(names), "mode": "fixed" if fixed is not None else "optimized",
                       "fixed": None if fixed is None else fixed.tolist(),
                       "initial": None if initial is None else initial.tolist(),
                       "source_run_id": parameter_source_run_id},
        "optimizer": None if optimizer is None else optimizer.to_dict(),
        "budget": None if budget is None else asdict(budget),
        "execution": _execution_metadata(n, noise, statevector_backend),
    }

    def pipeline(data: FeatureData, tracker: RunTracker) -> SolverResult:
        with tracker.stage("preprocessing"):
            representation, fit = prepare_representation(
                data, scaling=scaling, pca_components=pca_components, input_metadata=metadata,
            )
            tracker.record_representation(representation, fit=fit)
        with tracker.stage("graph"):
            graph = build_similarity_graph(representation, graph_config, representation_metadata=fit)
            tracker.record_graph(graph)
        with tracker.stage("qaoa_training"):
            trainer = QAOAObjective(graph, config.penalty, p=config.p, shots=config.optimization_shots,
                                    seed=seeds["optimization_sampling"], noise=noise,
                                    statevector_backend=statevector_backend)
            details: dict[str, Any] = {"circuit": trainer.circuit.to_dict()}
            tracker.outputs["qaoa"] = details
            theta, run, failure = train_qaoa(trainer, parameters=fixed, optimizer=optimizer, budget=budget,
                                             initial_parameters=initial)
            if run is None:
                tracker.record_usage("training", ResourceUsage())
            else:
                details["optimizer_run"] = run.to_dict()
                if run.accounting_complete:
                    tracker.record_optimizer(run.result)
                else:
                    tracker.record_partial_usage("training", dict.fromkeys(asdict(ResourceUsage())), reason=(
                        "optimizer accounting incomplete; outputs.qaoa.optimizer_run holds the known lower bound"))
            if failure is not None:
                tracker.record_usage("final", ResourceUsage())
                return SolverResult(graph.sample_ids, None, "failed", reason=failure)
        with tracker.stage("final_sampling", phase="final"):
            details["parameters"] = theta.tolist()
            decoding, final, expectation = sample_and_decode(trainer, theta, config)
            tracker.record_usage("final", final)
            details.update(final_sampling=decoding.to_dict(), **_expectation_fields(expectation, noise))
            if record_partition_counts:
                details["partition_counts"] = {part.bitstring: part.count for part in decoding.partitions}
            return decoding.solver_result(graph.sample_ids)

    return runner(pipeline, features, dataset=dataset, configuration=configuration,
                  seeds={"qaoa_root": config.seed, "optimization_sampling": seeds["optimization_sampling"],
                         "final_sampling": seeds["final_sampling"],
                         "optimizer": None if optimizer is None else optimizer.seed},
                  kind=kind, project_root=project_root, output_dir=output_dir, run_id=run_id,
                  shared_setup_seconds=shared_setup_seconds, **evaluation_options)
