"""Budgeted COBYLA, first-order SPSA, and Adam behind the shared contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from numbers import Integral
from time import perf_counter
from typing import Any, Callable, Sequence
import warnings

import numpy as np
import pennylane as qml
from scipy.optimize import minimize

from .interfaces import (
    ObjectiveCallback, ObjectiveEvaluation, ObjectiveFailure, ObjectiveSpec,
    OptimizationBudget, OptimizerResult, ResourceUsage, _finite, _json_copy,
)
from .run_records import software_versions

ADAPTER_VERSION = 2
DEFAULT_SETTINGS = {
    "cobyla": {"rhobeg": .5, "tol": 1e-6, "max_evaluations": 80},
    "spsa": {"a": .1, "c": .1, "A": 5., "alpha": .602, "gamma": .101, "pairs": 1, "max_updates": 30},
    "adam": {"learning_rate": .05, "beta1": .9, "beta2": .999, "epsilon": 1e-8, "max_updates": 30},
}


@dataclass(frozen=True)
class OptimizerConfig:
    method: str
    settings: dict[str, Any] = field(default_factory=dict)
    seed: int = 42

    def __post_init__(self) -> None:
        if self.method not in DEFAULT_SETTINGS:
            raise ValueError("method must be cobyla, spsa, or adam")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        object.__setattr__(self, "seed", int(self.seed))
        supplied = _json_copy(self.settings)
        if supplied.keys() - DEFAULT_SETTINGS[self.method].keys():
            raise ValueError("unsupported optimizer settings")
        settings = {**DEFAULT_SETTINGS[self.method], **supplied}
        for name, value in settings.items():
            if name in ("pairs", "max_evaluations", "max_updates"):
                minimum = 0 if name == "max_updates" else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{name} must be an integer >= {minimum}")
            else:
                value = _finite(value, name)
                if name in ("beta1", "beta2"):
                    valid = 0 <= value < 1
                else:
                    valid = value >= 0 if name == "A" else value > 0
                if not valid:
                    raise ValueError(f"invalid {name}")
                settings[name] = value
        object.__setattr__(self, "settings", settings)

    def to_dict(self) -> dict[str, Any]:
        return {"adapter_version": ADAPTER_VERSION, "method": self.method, "settings": dict(self.settings),
                "seed": self.seed, "calibration": "disabled", "monitoring": "initial_and_each_spsa_adam_update",
                "selection": "best_evaluated" if self.method == "cobyla" else "last_monitored_iterate"}


def _bound(value: ResourceUsage) -> None:
    if not isinstance(value, ResourceUsage) or value.objective_evaluations < 1 or value.gradient_evaluations != 0:
        raise ValueError("objective bounds need positive evaluation counts and zero gradient counts")


def _times(usage: ResourceUsage, number: int) -> ResourceUsage:
    return ResourceUsage(**{name: value * number for name, value in asdict(usage).items()})


@dataclass(frozen=True)
class EvaluationRequest:
    objective: ObjectiveCallback
    parameters: np.ndarray
    spec: ObjectiveSpec
    bound: ResourceUsage

    def __post_init__(self) -> None:
        if not callable(self.objective) or not isinstance(self.spec, ObjectiveSpec):
            raise ValueError("request needs a callback and ObjectiveSpec")
        _bound(self.bound)
        theta = self.spec.validate_parameters(self.parameters)
        theta.flags.writeable = False
        object.__setattr__(self, "parameters", theta)


@dataclass(frozen=True)
class GradientPlan:
    spec: ObjectiveSpec
    parameters: np.ndarray
    requests: tuple[EvaluationRequest, ...]
    weights: np.ndarray
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        theta = self.spec.validate_parameters(self.parameters)
        requests = tuple(self.requests)
        weights = np.asarray(self.weights, dtype=float).copy()
        if (not requests or any(not isinstance(request, EvaluationRequest) for request in requests)
                or weights.shape != (len(theta), len(requests)) or not np.isfinite(weights).all()):
            raise ValueError("gradient plan needs finite d-by-request weights and complete requests")
        if any(request.spec.direction != self.spec.direction for request in requests):
            raise ValueError("gradient requests must use the target loss direction")
        theta.flags.writeable = weights.flags.writeable = False
        object.__setattr__(self, "parameters", theta)
        object.__setattr__(self, "requests", requests)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "metadata", _json_copy(self.metadata))

    @property
    def bound(self) -> ResourceUsage:
        usage = ResourceUsage()
        for request in self.requests:
            usage += request.bound
        return usage


GradientFactory = Callable[[np.ndarray, ObjectiveSpec], GradientPlan]


def central_difference_gradient(
    objective: ObjectiveCallback, spec: ObjectiveSpec, bound: ResourceUsage, *, step: float = 1e-4,
) -> GradientFactory:
    """Explicit 2d estimate route for checks; not an implicit sampled-QAOA choice."""
    _bound(bound)
    step = _finite(step, "step")
    if step <= 0:
        raise ValueError("step must be positive")

    def plan(parameters: np.ndarray, target: ObjectiveSpec) -> GradientPlan:
        if target.to_dict() != spec.to_dict():
            raise ValueError("gradient target differs from objective")
        theta = spec.validate_parameters(parameters)
        requests, columns = [], []
        for i in range(len(theta)):
            for sign in (1., -1.):
                shifted = theta.copy()
                shifted[i] += sign * step
                requests.append(EvaluationRequest(objective, shifted, spec, bound))
                column = np.zeros(len(theta))
                column[i] = sign / (2 * step)
                columns.append(column)
        return GradientPlan(spec, theta, tuple(requests), np.column_stack(columns),
                            {"method": "central_difference", "step": step, "requests": 2 * len(theta)})

    return plan


def pauli_rotation_gradient(
    expanded_objective: ObjectiveCallback, expanded_spec: ObjectiveSpec, bound: ResourceUsage, *,
    parameter_map: np.ndarray, gate_types: Sequence[str], offset: np.ndarray | None = None,
) -> GradientFactory:
    """Gate-wise two-shift recipes plus chain rule for affine shared angles.

    Providers must actually implement the declared standard RX/RY/RZ/RZZ gates;
    this helper cannot inspect or validate an opaque production callback's circuit.
    """
    _bound(bound)
    mapping = np.asarray(parameter_map, dtype=float).copy()
    gates = tuple(gate_types)
    if (mapping.ndim != 2 or mapping.shape[0] != len(expanded_spec.parameter_names)
            or mapping.shape[1] < 1 or len(gates) != mapping.shape[0]
            or any(gate not in ("RX", "RY", "RZ", "RZZ") for gate in gates)
            or not np.isfinite(mapping).all() or not np.any(mapping)):
        raise ValueError("supported Pauli rotations and a finite gate-by-shared-parameter map are required")
    bias = np.zeros(len(gates)) if offset is None else expanded_spec.validate_parameters(offset)
    active_gates = np.flatnonzero(np.any(mapping, axis=1))

    def plan(parameters: np.ndarray, target: ObjectiveSpec) -> GradientPlan:
        theta = target.validate_parameters(parameters)
        if len(theta) != mapping.shape[1] or target.direction != expanded_spec.direction:
            raise ValueError("shared parameter schema/direction differs from gradient map")
        angles = mapping @ theta + bias
        requests, columns = [], []
        for i in active_gates:
            for sign in (1., -1.):
                shifted = angles.copy()
                shifted[i] += sign * np.pi / 2
                requests.append(EvaluationRequest(expanded_objective, shifted, expanded_spec, bound))
                columns.append(sign * .5 * mapping[i])
        return GradientPlan(target, theta, tuple(requests), np.column_stack(columns),
                            {"method": "gatewise_pauli_parameter_shift", "gate_types": list(gates),
                             "parameter_map": mapping.tolist(), "offset": bias.tolist(),
                             "requests": len(requests), "shared_parameters": len(theta)})

    return plan


@dataclass(frozen=True)
class OptimizationProblem:
    objective: ObjectiveCallback
    spec: ObjectiveSpec
    evaluation_bound: ResourceUsage
    gradient_factory: GradientFactory | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not callable(self.objective) or not isinstance(self.spec, ObjectiveSpec):
            raise ValueError("problem needs an objective callback and specification")
        _bound(self.evaluation_bound)
        if self.gradient_factory is not None and not callable(self.gradient_factory):
            raise ValueError("gradient_factory must be callable")
        object.__setattr__(self, "metadata", _json_copy(self.metadata))


class _BudgetStop(RuntimeError):
    pass


class _EvaluationError(RuntimeError):
    pass


class _Ledger:
    def __init__(self, budget: OptimizationBudget, started: float):
        self.budget = budget
        self.started = started
        self.usage = ResourceUsage()
        self.purposes = {name: ResourceUsage() for name in ("optimization", "gradient", "monitoring", "calibration")}
        self.trace: list[dict[str, Any]] = []
        self.trace_elapsed_seconds: list[float] = []
        self.accounting_complete = True
        self.best: tuple[np.ndarray, float] | None = None

    def reserve(self, bound: ResourceUsage) -> None:
        if not self.budget.allows(self.usage + bound):
            raise _BudgetStop("budget_exhausted_before_complete_work_unit")

    def charge(self, purpose: str, usage: ResourceUsage) -> None:
        self.usage += usage
        self.purposes[purpose] += usage

    def evaluate(self, request: EvaluationRequest, purpose: str) -> float:
        self.reserve(request.bound)
        entry = {"kind": "objective", "purpose": purpose, "objective": request.spec.name,
                 "parameters": request.parameters.tolist(), "status": "failed", "raw_value": None, "loss": None,
                 "resources": None, "cumulative_resources": None, "reason": None}
        self.trace.append(entry)
        try:
            evaluation = request.objective(request.parameters.copy())
        except ObjectiveFailure as exc:
            self.charge(purpose, exc.resources)
            entry.update(resources=asdict(exc.resources), cumulative_resources=asdict(self.usage), reason=str(exc))
            if any(getattr(exc.resources, name) > value for name, value in asdict(request.bound).items()):
                entry["reason"] += "; declared_resource_bound_exceeded"
            raise _EvaluationError(entry["reason"]) from exc
        except Exception as exc:
            self.accounting_complete = False
            entry["reason"] = f"accounting_incomplete: {type(exc).__name__}: {exc}"
            raise _EvaluationError(entry["reason"]) from exc
        finally:
            self.trace_elapsed_seconds.append(perf_counter() - self.started)
        if not isinstance(evaluation, ObjectiveEvaluation):
            self.accounting_complete = False
            entry["reason"] = "accounting_incomplete: callback did not return ObjectiveEvaluation"
            raise _EvaluationError(entry["reason"])
        self.charge(purpose, evaluation.resources)
        entry.update(resources=asdict(evaluation.resources), cumulative_resources=asdict(self.usage))
        if any(getattr(evaluation.resources, name) > value for name, value in asdict(request.bound).items()):
            entry["reason"] = "declared_resource_bound_exceeded"
            raise _EvaluationError(entry["reason"])
        if evaluation.resources.objective_evaluations < 1:
            entry["reason"] = "objective evaluation was not counted"
            raise _EvaluationError(entry["reason"])
        if not np.isclose(evaluation.loss, request.spec.to_loss(evaluation.raw_value), rtol=1e-10, atol=1e-12):
            entry["reason"] = "objective_loss_direction_mismatch"
            raise _EvaluationError(entry["reason"])
        entry.update(status="completed", raw_value=evaluation.raw_value, loss=evaluation.loss)
        if self.best is None or evaluation.loss < self.best[1]:
            self.best = (request.parameters, evaluation.loss)
        return evaluation.loss

    def gradient(self, plan: GradientPlan) -> np.ndarray:
        """Execute a gradient after reserving the entire update, including monitoring."""
        losses = [self.evaluate(request, "gradient") for request in plan.requests]
        values = plan.weights @ np.asarray(losses)
        self.complete_gradient(plan.parameters, values)
        return values

    def complete_gradient(self, parameters: np.ndarray, values: np.ndarray) -> None:
        if not np.isfinite(values).all():
            raise _EvaluationError("nonfinite_gradient")
        usage = ResourceUsage(gradient_evaluations=1)
        self.charge("gradient", usage)
        self.trace.append({"kind": "gradient_complete", "purpose": "gradient", "status": "completed",
                           "parameters": parameters.tolist(), "gradient": values.tolist(), "loss": None,
                           "resources": asdict(usage), "cumulative_resources": asdict(self.usage), "reason": None})
        self.trace_elapsed_seconds.append(perf_counter() - self.started)


@dataclass(frozen=True)
class OptimizerRun:
    result: OptimizerResult
    metadata: dict[str, Any]
    trace: tuple[dict[str, Any], ...]
    accounting_complete: bool

    def to_dict(self) -> dict[str, Any]:
        return _json_copy({"result": self.result.to_dict(), **self.metadata, "trace": list(self.trace),
                           "accounting_complete": self.accounting_complete,
                           "resources_interpretation": "actual" if self.accounting_complete else "known_lower_bound"})


def run_optimizer(
    problem: OptimizationProblem, initial_parameters: np.ndarray, *, config: OptimizerConfig,
    budget: OptimizationBudget, restart_index: int = 0,
) -> OptimizerRun:
    """One fresh attempt; returned detailed metadata supplements OptimizerResult."""
    if not isinstance(problem, OptimizationProblem) or not isinstance(config, OptimizerConfig) or not isinstance(budget, OptimizationBudget):
        raise ValueError("problem, config, and budget must use the declared classes")
    if type(restart_index) is not int or restart_index < 0:
        raise ValueError("restart_index must be a nonnegative integer")
    config = OptimizerConfig(config.method, config.settings, config.seed)
    method = config.method
    theta = problem.spec.validate_parameters(initial_parameters)
    initial = theta.copy()
    if method == "adam" and problem.gradient_factory is None:
        raise ValueError("Adam requires an explicit gradient_factory")
    settings = config.settings
    loss, updates = None, 0
    status, termination = "completed", "update_limit_reached"
    backend_result, gradient_plans = None, []
    backend_notices = []
    started = perf_counter()
    ledger = _Ledger(budget, started)

    def request(parameters):
        return EvaluationRequest(problem.objective, parameters, problem.spec, problem.evaluation_bound)

    try:
        if method == "cobyla":
            cobyla_calls = 0

            def objective(parameters):
                nonlocal cobyla_calls
                # Some backend versions increase very small maxiter settings.
                if cobyla_calls >= settings["max_evaluations"]:
                    raise _BudgetStop("cobyla_function_evaluation_limit_reached")
                ledger.reserve(problem.evaluation_bound)
                cobyla_calls += 1
                return ledger.evaluate(request(parameters), "optimization")

            with warnings.catch_warnings(record=True) as backend_notices:
                warnings.simplefilter("always")
                backend = minimize(objective, theta, method="COBYLA", options={
                    "rhobeg": settings["rhobeg"], "tol": settings["tol"],
                    "maxiter": settings["max_evaluations"], "disp": False,
                })
            backend_result = {"success": bool(backend.success), "status": int(backend.status),
                              "message": str(backend.message), "nfev": int(backend.nfev)}
            termination = "backend_success" if backend.success else "backend_stopped_without_success"
        else:
            if method == "spsa":
                rng = np.random.default_rng(config.seed)
                pairs = settings["pairs"]
                update_bound = _times(problem.evaluation_bound, 2 * pairs + 1)
            else:
                adam = qml.AdamOptimizer(
                    stepsize=settings["learning_rate"], beta1=settings["beta1"],
                    beta2=settings["beta2"], eps=settings["epsilon"],
                )
            loss = ledger.evaluate(request(theta), "monitoring")
            for t in range(1, settings["max_updates"] + 1):
                if method == "spsa":
                    # Each pair probes both sides of the current angles. Reserve the new cost check too.
                    ledger.reserve(update_bound)
                    c = settings["c"] / t**settings["gamma"]
                    step_size = settings["a"] / (settings["A"] + t)**settings["alpha"]
                    gradient = np.zeros(len(theta))
                    for _ in range(pairs):
                        delta = rng.choice([-1., 1.], size=len(theta))
                        plus = ledger.evaluate(request(theta + c * delta), "gradient")
                        minus = ledger.evaluate(request(theta - c * delta), "gradient")
                        gradient += (plus - minus) * delta / (2 * c * pairs)
                    ledger.complete_gradient(theta, gradient)
                    updated = theta - step_size * gradient
                else:
                    plan = problem.gradient_factory(theta.copy(), problem.spec)
                    if (not isinstance(plan, GradientPlan) or plan.spec.to_dict() != problem.spec.to_dict()
                            or not np.array_equal(plan.parameters, theta)):
                        raise ValueError("gradient plan does not match target parameters/specification")
                    gradient_bound = plan.bound
                    ledger.reserve(gradient_bound + problem.evaluation_bound)
                    gradient_plans.append({"update": t, **plan.metadata, "weights": plan.weights.tolist(),
                                           "resource_bound": asdict(gradient_bound)})
                    gradient = ledger.gradient(plan)
                    # The gradient is already accounted for. Apply it without evaluating the objective again.
                    trainable = qml.numpy.array(theta, requires_grad=True)
                    (updated,) = adam.apply_grad((gradient,), (trainable,))
                # Only replace the returned iterate after its matching cost is known.
                candidate = request(updated)
                loss = ledger.evaluate(candidate, "monitoring")
                theta = candidate.parameters
                updates += 1
    except _BudgetStop as exc:
        termination = str(exc)
    except Exception as exc:
        status, termination = "failed", f"{type(exc).__name__}: {exc}"
    if method == "cobyla" and ledger.best is not None:
        theta, loss = ledger.best
    elapsed = perf_counter() - started
    result = OptimizerResult(problem.spec.parameter_names, theta, loss, status, termination, ledger.usage)
    metadata = {"configuration": config.to_dict(), "versions": software_versions(),
                "objective": problem.spec.to_dict(), "problem": _json_copy(problem.metadata),
                "initial_parameters": initial.tolist(), "restart_index": restart_index,
                "budget": asdict(budget), "evaluation_bound": asdict(problem.evaluation_bound),
                "completed_updates": None if method == "cobyla" else updates,
                "backend_result": backend_result,
                "backend_warnings": [f"{notice.category.__name__}: {notice.message}" for notice in backend_notices],
                "gradient_plans": gradient_plans,
                "usage_by_purpose": {name: asdict(usage) for name, usage in ledger.purposes.items()},
                "elapsed_seconds": elapsed, "trace_elapsed_seconds": ledger.trace_elapsed_seconds}
    return OptimizerRun(result, metadata, tuple(ledger.trace), ledger.accounting_complete)


@dataclass(frozen=True)
class OptimizerAdapter:
    """Callable with Issue #10's Optimizer signature; every call has fresh state."""
    config: OptimizerConfig
    evaluation_bound: ResourceUsage
    gradient_factory: GradientFactory | None = None

    def __call__(self, objective, initial_parameters, *, spec, budget) -> OptimizerResult:
        problem = OptimizationProblem(objective, spec, self.evaluation_bound, self.gradient_factory)
        run = run_optimizer(problem, initial_parameters, config=self.config, budget=budget)
        if not run.accounting_complete:
            raise RuntimeError("optimizer accounting incomplete; use the detailed run to inspect known partial work")
        return run.result


def run_optimizer_restarts(
    problem_factory: Callable[[int], OptimizationProblem], initial_vectors: Sequence[np.ndarray], *,
    config: OptimizerConfig, budget: OptimizationBudget,
) -> dict[str, Any]:
    """Fresh provider/optimizer state per restart, charged to one shared budget."""
    starts = list(initial_vectors)
    if not starts:
        raise ValueError("at least one initial vector is required")
    used, runs = ResourceUsage(), []
    complete = True
    reason = "requested_restarts_completed"
    for index, initial in enumerate(starts):
        if used.objective_evaluations >= budget.max_objective_evaluations or used.shots > budget.max_shots:
            reason = "shared_budget_exhausted"
            break
        remaining = OptimizationBudget(budget.max_objective_evaluations - used.objective_evaluations,
                                       budget.max_shots - used.shots)
        seed, provider_seed = (int(value) for value in np.random.SeedSequence([config.seed, index]).generate_state(2))
        run = run_optimizer(problem_factory(provider_seed), initial, config=replace(config, seed=seed),
                            budget=remaining, restart_index=index)
        used += run.result.resources
        runs.append({**run.to_dict(), "provider_seed": provider_seed})
        if not run.accounting_complete:
            complete, reason = False, "stopped_after_incomplete_accounting"
            break
        if "declared_resource_bound_exceeded" in run.result.termination_reason:
            reason = "stopped_after_provider_bound_violation"
            break
        if not budget.allows(used):
            reason = "stopped_after_provider_budget_violation"
            break
    return {"requested_restarts": len(starts), "attempted_restarts": len(runs), "runs": runs,
            "resources": asdict(used), "budget": asdict(budget), "accounting_complete": complete,
            "termination_reason": reason, "selection": "none; assess candidates with separately budgeted fresh evaluations"}
