"""Small optimizer/gradient checks, independent of production QAOA and datasets."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from .interfaces import ObjectiveEvaluation, ObjectiveSpec, ResourceUsage, _finite
from .optimizers import OptimizationProblem, central_difference_gradient, pauli_rotation_gradient


def quadratic_problem(*, seed: int = 42, noise_std: float = 0., step: float = 1e-4) -> OptimizationProblem:
    """Known minimum at (0,0); optional Gaussian objective noise is synthetic only."""
    noise_std = _finite(noise_std, "noise_std")
    if noise_std < 0:
        raise ValueError("noise_std cannot be negative")
    spec = ObjectiveSpec("synthetic_squared_parameters_v1", ("theta_0", "theta_1"))
    rng = np.random.default_rng(seed)
    usage = ResourceUsage(objective_evaluations=1)

    def objective(parameters):
        theta = spec.validate_parameters(parameters)
        raw = float(theta @ theta)
        if noise_std:
            raw += float(rng.normal(0., noise_std))
        return ObjectiveEvaluation(raw, spec.to_loss(raw), usage)

    return OptimizationProblem(objective, spec, usage,
                               central_difference_gradient(objective, spec, usage, step=step),
                               {"kind": "classical_synthetic", "known_minimum": [0., 0.],
                                "noise_std": noise_std, "noise_seed": seed, "finite_difference_step": step})


class SharedAngleQAOAFixture:
    """Three-qubit weighted-path MaxCut, p=1, for shared-angle route verification.

    NumPy statevector simulation with optional sampled computational-basis outcomes.
    It is a validation fixture, not the Issue #16 production QAOA implementation.
    """

    def __init__(self, *, shots: int = 0, seed: int = 314):
        if isinstance(shots, bool) or not isinstance(shots, Integral) or shots < 0:
            raise ValueError("shots must be a nonnegative integer; zero selects exact reference mode")
        self.shots = int(shots)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.spec = ObjectiveSpec("fixture_weighted_path_maxcut_v1", ("gamma_0", "beta_0"), "maximize",
                                  {"p": 1, "wires": [0, 1, 2], "edges": [[0, 1, .7], [1, 2, 1.3]]})
        self.expanded_spec = ObjectiveSpec("fixture_expanded_gate_angles_v1",
                                           ("zz_01", "zz_12", "x_0", "x_1", "x_2"), "maximize")
        self.parameter_map = np.array([[-.7, 0.], [-1.3, 0.], [0., 2.], [0., 2.], [0., 2.]])
        self.usage = ResourceUsage(objective_evaluations=1, circuit_executions=1, shots=self.shots)
        basis = np.arange(8)
        self.z = tuple(1 - 2 * ((basis >> wire) & 1) for wire in range(3))
        self.costs = .7 * (1 - self.z[0] * self.z[1]) / 2 + 1.3 * (1 - self.z[1] * self.z[2]) / 2

    def probabilities(self, gate_angles: np.ndarray) -> np.ndarray:
        angles = self.expanded_spec.validate_parameters(gate_angles)
        state = np.ones(8, dtype=complex) / np.sqrt(8)
        state *= np.exp(-.5j * (angles[0] * self.z[0] * self.z[1] + angles[1] * self.z[1] * self.z[2]))
        basis = np.arange(8)
        for wire, angle in enumerate(angles[2:]):
            state = np.cos(angle / 2) * state - 1j * np.sin(angle / 2) * state[basis ^ (1 << wire)]
        probabilities = np.abs(state)**2
        return probabilities / probabilities.sum()

    def exact_raw(self, parameters: np.ndarray) -> float:
        """Uncharged test reference; never passed as an optimizer's free gradient."""
        theta = self.spec.validate_parameters(parameters)
        return float(self.probabilities(self.parameter_map @ theta) @ self.costs)

    def expanded_objective(self, gate_angles: np.ndarray) -> ObjectiveEvaluation:
        probabilities = self.probabilities(gate_angles)
        if self.shots:
            outcomes = self.rng.choice(8, size=self.shots, p=probabilities)
            raw = float(self.costs[outcomes].mean())
        else:
            raw = float(probabilities @ self.costs)
        return ObjectiveEvaluation(raw, self.expanded_spec.to_loss(raw), self.usage)

    def objective(self, parameters: np.ndarray) -> ObjectiveEvaluation:
        theta = self.spec.validate_parameters(parameters)
        return self.expanded_objective(self.parameter_map @ theta)

    def problem(self) -> OptimizationProblem:
        gradient = pauli_rotation_gradient(self.expanded_objective, self.expanded_spec, self.usage,
                                           parameter_map=self.parameter_map,
                                           gate_types=("RZZ", "RZZ", "RX", "RX", "RX"))
        return OptimizationProblem(self.objective, self.spec, self.usage, gradient,
                                   {"kind": "shared_parameter_qaoa_validation_fixture", "backend": "numpy_statevector",
                                    "mode": "finite_shots" if self.shots else "exact_reference",
                                    "shots_per_circuit": self.shots, "sampling_seed": self.seed,
                                    "execution_unit": "one_logical_numpy_circuit_simulation",
                                    "production_integration": "pending_issue_16"})
