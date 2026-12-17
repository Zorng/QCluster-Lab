"""Synthetic handoff examples, not optimizer or clustering benchmark results."""

from dataclasses import asdict
from typing import Literal

import numpy as np

from .data import EvaluationLabels, FeatureData
from .interfaces import (
    RUN_RECORD_VERSION, ObjectiveCallback, ObjectiveEvaluation, ObjectiveSpec,
    OptimizationBudget, OptimizerResult, ResourceUsage, RunRecord, SolverResult,
    WeightedGraph, validate_representation,
)

FIXTURE_IDS = ("fixture-a", "fixture-b", "fixture-c", "fixture-d")


def feature_fixture() -> FeatureData:
    """Four invented points; independent arrays on every call."""
    return FeatureData(FIXTURE_IDS, ("coordinate_x", "coordinate_y"),
                       np.array([[0., 0.], [0., 1.], [4., 4.], [4., 5.]]))


def label_fixture() -> EvaluationLabels:
    return EvaluationLabels(FIXTURE_IDS, ("B", "B", "M", "M"))


def graph_fixture(representation: FeatureData) -> WeightedGraph:
    """A fixed graph, not a distance-to-similarity implementation."""
    validate_representation(representation, expected_ids=FIXTURE_IDS)
    return WeightedGraph(FIXTURE_IDS, np.array([
        [0., 1., 0., 0.], [1., 0., 0., 0.],
        [0., 0., 0., 1.], [0., 0., 1., 0.],
    ]), {"method": "fixed_fixture_graph", "fixture_version": 1})


def objective_fixture() -> tuple[ObjectiveSpec, ObjectiveCallback]:
    """Simple classical quadratic; deliberately independent of a clustering loss."""
    spec = ObjectiveSpec("fixture_squared_parameters_v1", ("theta_0", "theta_1"),
                         configuration={"kind": "fixture", "offset": 0.0})

    def evaluate(parameters: np.ndarray) -> ObjectiveEvaluation:
        theta = spec.validate_parameters(parameters)
        raw = float(theta @ theta)
        return ObjectiveEvaluation(raw, spec.to_loss(raw), ResourceUsage(objective_evaluations=1))

    return spec, evaluate


def optimizer_fixture(
    objective: ObjectiveCallback, initial_parameters: np.ndarray, *,
    spec: ObjectiveSpec, budget: OptimizationBudget,
) -> OptimizerResult:
    """One classical fixture evaluation, returning the unchanged initial vector.

    Only for the zero-shot objective_fixture callback, not for device objectives.
    """
    theta = spec.validate_parameters(initial_parameters)
    expected_usage = ResourceUsage(objective_evaluations=1)
    if not budget.allows(expected_usage):
        return OptimizerResult(spec.parameter_names, theta, None, "completed",
                               "budget_exhausted_before_fixture_evaluation", ResourceUsage())
    evaluation = objective(theta)
    if evaluation.resources != expected_usage:
        raise ValueError("optimizer fixture requires a one-estimate, zero-shot fixture callback")
    if evaluation.loss != spec.to_loss(evaluation.raw_value):
        raise ValueError("objective callback does not follow the declared cost direction")
    return OptimizerResult(spec.parameter_names, theta, evaluation.loss, "completed",
                           "fixture_no_search", evaluation.resources)


def solver_fixture(
    graph: WeightedGraph, *, outcome: Literal["valid", "invalid", "failed"] = "valid",
) -> SolverResult:
    """Predetermined partitions for interface tests; no graph search is performed."""
    if graph.sample_ids != FIXTURE_IDS:
        raise ValueError("solver fixture expects the four fixture IDs in order")
    if outcome == "valid":
        return SolverResult(graph.sample_ids, (0, 0, 1, 1), "completed")
    if outcome == "invalid":
        return SolverResult(graph.sample_ids, (0, 0, 0, 0), "completed",
                            reason="only_one_nonempty_group")
    if outcome == "failed":
        return SolverResult(graph.sample_ids, None, "failed", reason="fixture_solver_failure")
    raise ValueError("unknown fixture outcome")


def run_record_fixture(
    outcome: Literal["valid", "invalid", "failed"] = "valid",
) -> RunRecord:
    """Versioned JSON example for #11, with unknown provenance/times explicit."""
    features = feature_fixture()
    graph = graph_fixture(features)
    spec, objective = objective_fixture()
    optimizer = optimizer_fixture(objective, np.array([1., -1.]), spec=spec,
                                  budget=OptimizationBudget(1, 0))
    solver = solver_fixture(graph, outcome=outcome)
    return RunRecord(
        schema_version=RUN_RECORD_VERSION, kind="fixture", run_id=f"handoff-v1-{outcome}",
        code={"commit": None, "dirty": None},
        dataset={"id": "synthetic-four-points-v1", "sha256": None, "source": "fixtures.feature_fixture"},
        sample_ids=list(features.sample_ids),
        configuration={"representation": {"kind": "synthetic", "feature_names": list(features.feature_names),
                                           "fit": None},
                       "graph": {"construction": graph.construction, "weights": graph.weights.tolist()},
                       "objective": spec.to_dict(), "solver": {"name": "fixture", "n_clusters": 2},
                       "optimizer": {"name": "fixture_no_search"},
                       "budget": asdict(OptimizationBudget(1, 0)),
                       "execution": {"mode": "classical_fixture", "backend": None, "noise": None},
                       "decoding": {"policy": "predetermined_fixture_labels"}},
        seeds={"subset": None, "initialization": None, "optimizer": None,
               "compilation": None, "training_shots": None, "final_shots": None},
        versions={"python": None, "numpy": None},
        outputs={"optimizer": optimizer.to_dict(), "solver": solver.to_dict()},
        validity={"valid": solver.valid, "reason": solver.reason},
        resources={"training": asdict(optimizer.resources), "final": asdict(ResourceUsage()),
                   "diagnostic": asdict(ResourceUsage()), "total": asdict(optimizer.resources)},
        timing={"boundary": "preprocessing_to_partition_v1", "end_to_end_seconds": None,
                "components_seconds": {}, "metrics_seconds": None, "diagnostic_seconds": None},
        metrics={name: {"value": None, "reason": "not_computed_in_fixture"}
                 for name in ("silhouette", "ari")},
        status=solver.status, failure_reason=solver.reason if solver.status == "failed" else None,
        reuse={"reused": False, "source_run_id": None, "cache_key": None},
    )
