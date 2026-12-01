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
* Finite-shot estimates draw computational-basis outcomes from the device's output
  distribution with a seeded NumPy generator (ideal sampling on a statevector device).
* An assignment's reported cost is recomputed from the original definition, separately
  from the expected cost. See ``decode_counts`` for the selection policy.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from numbers import Integral
from typing import Any, Mapping, Sequence

import numpy as np
import pennylane as qml
from numpy.typing import NDArray

from .interfaces import (
    ObjectiveEvaluation, ObjectiveSpec, OptimizationBudget, ResourceUsage, SolverResult, WeightedGraph,
)
from .objective import (
    EXACT_MAX_VERTICES, TIE_TOLERANCE, IsingHamiltonian, is_valid_partition, objective_configuration,
    original_cost, to_ising,
)
from .optimizers import OptimizationProblem, OptimizerConfig, OptimizerRun, pauli_rotation_gradient, run_optimizer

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

    def apply(self, gate_angles: Sequence[float]) -> None:
        """Queue the circuit's operations (inside a PennyLane QNode or tape)."""
        for wire in range(self.n):
            qml.Hadamard(wires=wire)
        for kind, wires, angle in zip(self.gate_types, self.gate_wires, gate_angles):
            if kind == "RZZ":
                qml.IsingZZ(angle, wires=list(wires))
            elif kind == "RZ":
                qml.RZ(angle, wires=wires[0])
            else:
                qml.RX(angle, wires=wires[0])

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


class QAOAObjective:
    """``ObjectiveCallback`` returning the expected original cost at shared angles.

    ``shots=0`` returns the exact expectation from the output distribution (an ideal
    reference). ``shots > 0`` returns the sample mean of the costs of ``shots`` measured
    assignments. Each call reports one objective evaluation, one circuit execution and
    its shots. Create a fresh instance for each independent run: the sampling generator
    is stateful. Pass ``device`` to run on another PennyLane device (for example a
    noisy one); the cost definition does not change.
    """

    def __init__(self, graph: WeightedGraph, penalty: float, *, p: int = 1, shots: int = 0,
                 seed: int = 0, device: Any = None) -> None:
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
        self.costs = self.hamiltonian.diagonal()
        self.device = device if device is not None else qml.device("default.qubit", wires=n)

        def circuit(angles):
            self.circuit.apply(angles)
            return qml.probs(wires=range(n))

        self._qnode = qml.QNode(circuit, self.device)
        config = {"objective": objective_configuration(self.penalty), "circuit": self.circuit.to_dict(),
                  "estimator": "exact_expectation" if self.shots == 0 else "sample_mean_of_measured_costs",
                  "shots": self.shots, "sampling_seed": self.seed, "device": self.device.name,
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
        return probs / probs.sum()

    def probabilities(self, theta: NDArray[Any]) -> NDArray[np.float64]:
        return self.probabilities_at(self.circuit.gate_angles(self.spec.validate_parameters(theta)))

    def exact_expectation(self, theta: NDArray[Any]) -> float:
        """Uncharged simulator reference ``<H_C>``; never a free value inside a sampled comparison."""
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
            "circuit_resources": self.circuit.resources()})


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

    def to_dict(self) -> dict[str, Any]:
        return {"config": self.config.to_dict(), "circuit": self.circuit,
                "parameters": None if self.parameters is None else self.parameters.tolist(),
                "optimizer": None if self.optimizer is None else self.optimizer.to_dict(),
                "final_sampling": None if self.decoding is None else self.decoding.to_dict(),
                "final_sampling_resources": asdict(self.final_resources),
                "ideal_expected_cost": self.ideal_expected_cost,
                "ideal_expected_cost_note": "uncharged statevector diagnostic at the returned parameters",
                "solver_result": self.solver_result.to_dict()}


def run_qaoa(graph: WeightedGraph, config: QAOAConfig = QAOAConfig(), *,
             parameters: NDArray[Any] | None = None, optimizer: OptimizerConfig | None = None,
             budget: OptimizationBudget | None = None, initial_parameters: NDArray[Any] | None = None,
             device: Any = None) -> QAOARun:
    """Fixed parameters (``parameters``) or Issue #23 optimization, then final sampling + decoding.

    Final samples use a fresh generator, so training samples never choose the answer.
    """
    if not isinstance(config, QAOAConfig):
        raise TypeError("config must be a QAOAConfig")
    if (parameters is None) == (optimizer is None):
        raise ValueError("give exactly one of fixed parameters or an optimizer configuration")
    seeds = config.seeds()
    trainer = QAOAObjective(graph, config.penalty, p=config.p, shots=config.optimization_shots,
                            seed=seeds["optimization_sampling"], device=device)
    circuit = trainer.circuit.to_dict()
    run = None
    if optimizer is not None:
        if budget is None or initial_parameters is None:
            raise ValueError("optimization needs a budget and initial parameters")
        run = run_optimizer(trainer.problem(), initial_parameters, config=optimizer, budget=budget)
        theta = run.result.parameters
        if theta is None:
            failed = SolverResult(graph.sample_ids, None, "failed", reason=f"optimizer: {run.result.termination_reason}")
            return QAOARun(config, None, run, None, ResourceUsage(), None, circuit, failed)
    else:
        theta = trainer.spec.validate_parameters(parameters)
    theta = np.array(theta, dtype=np.float64)
    probabilities = trainer.probabilities(theta)
    rng = np.random.default_rng(seeds["final_sampling"])
    indices = trainer.sample(probabilities, config.final_shots, rng)
    decoding = decode_counts(indices_to_counts(indices, trainer.n), graph, config.penalty)
    final = ResourceUsage(circuit_executions=1, shots=config.final_shots)
    ideal = float(probabilities @ trainer.costs)
    return QAOARun(config, theta, run, decoding, final, ideal, circuit, decoding.solver_result(graph.sample_ids))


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
