"""Proposed v1 Python handoffs; no graph, clustering, or quantum algorithm."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from typing import Any, Literal, Protocol, TypedDict
import json

import numpy as np
from numpy.typing import NDArray

from .data import FeatureData
from .preprocessing import _validate

RUN_RECORD_VERSION = 1


def _names(values: tuple[str, ...], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence, not a string")
    result = tuple(values)
    if not result or any(not isinstance(v, str) or not v for v in result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique nonempty strings")
    return result


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _json_copy(value: dict[str, Any]) -> dict[str, Any]:
    def check_keys(item: Any) -> None:
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("metadata keys must be strings")
            for child in item.values():
                check_keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_keys(child)

    if not isinstance(value, dict):
        raise ValueError("metadata must be a JSON object")
    check_keys(value)
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("metadata must contain finite JSON-compatible values") from exc


def validate_representation(
    data: FeatureData, *, expected_ids: tuple[str, ...] | None = None,
) -> FeatureData:
    """Validate existing FeatureData and return an independent numeric copy."""
    if not isinstance(data, FeatureData):
        raise ValueError("representation must be FeatureData, without evaluation labels")
    x = _validate(data)
    if expected_ids is not None and tuple(data.sample_ids) != tuple(expected_ids):
        raise ValueError("representation sample IDs or row order changed")
    return FeatureData(tuple(data.sample_ids), tuple(data.feature_names), x)


@dataclass(frozen=True)
class WeightedGraph:
    """Undirected similarity graph; row/column i refers to sample_ids[i]."""

    sample_ids: tuple[str, ...]
    weights: NDArray[np.float64]
    construction: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = _names(self.sample_ids, "sample_ids")
        w = np.asarray(self.weights)
        if len(ids) < 2 or w.shape != (len(ids), len(ids)) or w.dtype.kind not in "iuf":
            raise ValueError("weights must be a numeric (n, n) matrix for n >= 2 IDs")
        w = w.astype(np.float64, copy=True)
        if not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("similarity weights must be finite and nonnegative")
        if not np.array_equal(w, w.T) or np.any(np.diag(w) != 0):
            raise ValueError("weights must be symmetric with a zero diagonal")
        w.flags.writeable = False
        object.__setattr__(self, "sample_ids", ids)
        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "construction", _json_copy(self.construction))


@dataclass(frozen=True)
class ResourceUsage:
    """Actual usage: per-evaluation deltas or complete optimizer totals."""

    objective_evaluations: int = 0
    circuit_executions: int = 0
    shots: int = 0
    gradient_evaluations: int = 0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            object.__setattr__(self, name, _count(value, name))

    def __add__(self, other: ResourceUsage) -> ResourceUsage:
        if not isinstance(other, ResourceUsage):
            return NotImplemented
        return ResourceUsage(
            objective_evaluations=self.objective_evaluations + other.objective_evaluations,
            circuit_executions=self.circuit_executions + other.circuit_executions,
            shots=self.shots + other.shots,
            gradient_evaluations=self.gradient_evaluations + other.gradient_evaluations,
        )


@dataclass(frozen=True)
class OptimizationBudget:
    max_objective_evaluations: int
    max_shots: int

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            object.__setattr__(self, name, _count(value, name))

    def allows(self, usage: ResourceUsage) -> bool:
        return (usage.objective_evaluations <= self.max_objective_evaluations
                and usage.shots <= self.max_shots)


@dataclass(frozen=True)
class ObjectiveSpec:
    """Raw objective identity/direction and explicit parameter-vector ordering."""

    name: str
    parameter_names: tuple[str, ...]
    direction: Literal["minimize", "maximize"] = "minimize"
    configuration: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("objective name is required")
        if self.direction not in ("minimize", "maximize"):
            raise ValueError("direction must be minimize or maximize")
        object.__setattr__(self, "parameter_names", _names(self.parameter_names, "parameter_names"))
        object.__setattr__(self, "configuration", _json_copy(self.configuration))

    def validate_parameters(self, parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        theta = np.asarray(parameters)
        if theta.shape != (len(self.parameter_names),) or theta.dtype.kind not in "iuf":
            raise ValueError("parameters must be a numeric vector in the declared ordering")
        theta = theta.astype(np.float64, copy=True)
        if not np.isfinite(theta).all():
            raise ValueError("parameters must be finite")
        return theta

    def to_loss(self, raw_value: float) -> float:
        raw = _finite(raw_value, "raw_value")
        return raw if self.direction == "minimize" else -raw

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "parameter_names": list(self.parameter_names),
                "direction": self.direction, "configuration": _json_copy(self.configuration)}


@dataclass(frozen=True)
class ObjectiveEvaluation:
    raw_value: float
    loss: float
    resources: ResourceUsage

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_value", _finite(self.raw_value, "raw_value"))
        object.__setattr__(self, "loss", _finite(self.loss, "loss"))
        if not isinstance(self.resources, ResourceUsage):
            raise ValueError("evaluation resources must be ResourceUsage")


class ObjectiveCallback(Protocol):
    def __call__(self, parameters: NDArray[np.float64]) -> ObjectiveEvaluation: ...


class ObjectiveFailure(RuntimeError):
    """An evaluation failed after consuming the reported resource delta."""

    def __init__(self, message: str, resources: ResourceUsage) -> None:
        if not isinstance(message, str) or not message or not isinstance(resources, ResourceUsage):
            raise ValueError("objective failure needs a message and known resource usage")
        super().__init__(message)
        self.resources = resources


@dataclass(frozen=True)
class OptimizerResult:
    parameter_names: tuple[str, ...]
    parameters: NDArray[np.float64] | None
    loss: float | None
    status: Literal["completed", "failed"]
    termination_reason: str
    resources: ResourceUsage

    def __post_init__(self) -> None:
        names = _names(self.parameter_names, "parameter_names")
        if self.status not in ("completed", "failed"):
            raise ValueError("unknown optimizer status")
        if not isinstance(self.termination_reason, str) or not self.termination_reason:
            raise ValueError("termination_reason is required")
        if not isinstance(self.resources, ResourceUsage):
            raise ValueError("optimizer resources must be ResourceUsage")
        if self.status == "completed" and self.parameters is None:
            raise ValueError("completed optimizer must return parameters")
        if self.parameters is not None:
            theta = ObjectiveSpec("parameter_validation", names).validate_parameters(self.parameters)
            theta.flags.writeable = False
            object.__setattr__(self, "parameters", theta)
        if self.loss is not None:
            if self.parameters is None:
                raise ValueError("a reported loss needs corresponding parameters")
            object.__setattr__(self, "loss", _finite(self.loss, "loss"))
        object.__setattr__(self, "parameter_names", names)

    def to_dict(self) -> dict[str, Any]:
        return {"parameter_names": list(self.parameter_names),
                "parameters": None if self.parameters is None else self.parameters.tolist(),
                "loss": self.loss, "status": self.status,
                "termination_reason": self.termination_reason, "resources": asdict(self.resources)}


class Optimizer(Protocol):
    def __call__(
        self, objective: ObjectiveCallback, initial_parameters: NDArray[np.float64], *,
        spec: ObjectiveSpec, budget: OptimizationBudget,
    ) -> OptimizerResult: ...


@dataclass(frozen=True)
class SolverResult:
    sample_ids: tuple[str, ...]
    labels: tuple[int, ...] | None
    status: Literal["completed", "failed"]
    n_clusters: int = 2
    reason: str | None = None
    objective_value: float | None = None

    def __post_init__(self) -> None:
        ids = _names(self.sample_ids, "sample_ids")
        k = _count(self.n_clusters, "n_clusters")
        if not 2 <= k <= len(ids):
            raise ValueError("n_clusters must be between two and the sample count")
        if self.status not in ("completed", "failed"):
            raise ValueError("unknown solver status")
        if self.reason is not None and (not isinstance(self.reason, str) or not self.reason):
            raise ValueError("solver reason must be a nonempty string or None")
        if self.labels is not None:
            labels = tuple(_count(v, "cluster label") for v in self.labels)
            if len(labels) != len(ids):
                raise ValueError("one label per sample ID is required")
            object.__setattr__(self, "labels", labels)
        if self.objective_value is not None:
            object.__setattr__(self, "objective_value", _finite(self.objective_value, "objective_value"))
        object.__setattr__(self, "sample_ids", ids)
        object.__setattr__(self, "n_clusters", k)
        if not self.valid and self.reason is None:
            raise ValueError("invalid or failed solver output needs an explicit reason")

    @property
    def valid(self) -> bool:
        return (self.status == "completed" and self.labels is not None
                and len(set(self.labels)) == self.n_clusters)

    def to_dict(self) -> dict[str, Any]:
        return {"sample_ids": list(self.sample_ids),
                "labels": None if self.labels is None else list(self.labels),
                "status": self.status, "n_clusters": self.n_clusters, "valid": self.valid,
                "reason": self.reason, "objective_value": self.objective_value}


def validate_solver_output(
    result: SolverResult, expected_ids: tuple[str, ...], *, n_clusters: int = 2,
) -> SolverResult:
    if not isinstance(result, SolverResult):
        raise ValueError("solver must return SolverResult")
    if result.sample_ids != tuple(expected_ids):
        raise ValueError("solver sample IDs or row order differ from the input")
    if result.n_clusters != n_clusters:
        raise ValueError("solver cluster-count contract differs from the requested task")
    return result


class GraphBuilder(Protocol):
    def __call__(self, representation: FeatureData) -> WeightedGraph: ...


def validate_graph_output(graph: WeightedGraph, expected_ids: tuple[str, ...]) -> WeightedGraph:
    if not isinstance(graph, WeightedGraph) or graph.sample_ids != tuple(expected_ids):
        raise ValueError("graph sample IDs or vertex order differ from the representation")
    return graph


class Solver(Protocol):
    def __call__(self, graph: WeightedGraph) -> SolverResult: ...


class FeatureSolver(Protocol):
    """Feature-based baselines share result semantics without requiring a graph."""

    def __call__(self, representation: FeatureData) -> SolverResult: ...


class RunRecord(TypedDict):
    """Proposed shared JSON shape for #11; TypedDict is not a runtime validator."""

    schema_version: Literal[1]
    kind: Literal["fixture", "experiment"]
    run_id: str
    code: dict[str, Any]
    dataset: dict[str, Any]
    sample_ids: list[str]
    configuration: dict[str, Any]
    seeds: dict[str, int | None]
    versions: dict[str, str | None]
    outputs: dict[str, Any]
    validity: dict[str, Any]
    resources: dict[str, Any]
    timing: dict[str, Any]
    metrics: dict[str, Any]
    status: Literal["completed", "failed"]
    failure_reason: str | None
    reuse: dict[str, Any]
