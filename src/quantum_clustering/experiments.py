"""Notebook-callable experiment execution using the shared run-record v1."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from numbers import Real
from time import perf_counter
from typing import Any, Callable, Mapping
from uuid import uuid4
import json
import re

import numpy as np

from .data import EvaluationLabels, FeatureData
from .interfaces import (
    RUN_RECORD_VERSION, ObjectiveFailure, OptimizationBudget, OptimizerResult,
    ResourceUsage, RunRecord, SolverResult, WeightedGraph, _json_copy,
    validate_graph_output, validate_representation, validate_solver_output,
)
from .pca import fit_pca
from .preprocessing import fit_scaler
from .run_records import (
    RESOURCE_FIELDS, RESOURCE_PHASES, _feature_identity, _save_validated_run, code_provenance,
    software_versions, validate_run_record,
)

Metric = Callable[[FeatureData, SolverResult, EvaluationLabels | None], float]


class MetricUnavailable(ValueError):
    """An expected metric limitation, recorded as a null value with its reason."""


class RunTracker:
    """Collect component outputs, nonoverlapping timers, and reported resource usage."""

    def __init__(self, sample_ids: tuple[str, ...], budget: OptimizationBudget | None = None):
        self.sample_ids = sample_ids
        self.budget = budget
        self.outputs: dict[str, Any] = {"optimizer": None, "solver": None}
        self.components_seconds: dict[str, float] = {}
        self._usage: dict[str, dict[str, int | None] | None] = {
            "training": None, "final": None, "diagnostic": asdict(ResourceUsage()),
        }
        self._usage_reasons: dict[str, str] = {}
        self._optimizer_objects: list[OptimizerResult] = []
        self._active_stage: str | None = None
        self.failure_phase = "training"

    @contextmanager
    def stage(self, name: str, *, phase: str = "training"):
        if not isinstance(name, str) or not name or phase not in ("training", "final"):
            raise ValueError("stage needs a name and training/final resource phase")
        if self._active_stage is not None:
            raise ValueError("stage timers must not overlap or nest")
        self._active_stage = name
        start = perf_counter()
        try:
            yield
        except Exception:
            self.failure_phase = phase
            raise
        finally:
            self.components_seconds[name] = self.components_seconds.get(name, 0.) + perf_counter() - start
            self._active_stage = None

    def record_usage(self, phase: str, usage: ResourceUsage) -> None:
        if phase not in ("training", "final") or not isinstance(usage, ResourceUsage):
            raise ValueError("report training/final usage using ResourceUsage")
        self.record_partial_usage(phase, asdict(usage))

    def record_partial_usage(
        self, phase: str, usage: Mapping[str, int | None], *, reason: str | None = None,
    ) -> None:
        """Record known counters without inventing values for unexposed work."""
        if phase not in ("training", "final") or not isinstance(usage, Mapping) or set(usage) != set(RESOURCE_FIELDS):
            raise ValueError("partial usage needs all resource fields and a training/final phase")
        for value in usage.values():
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("resource counts must be nonnegative integers or None")
        if any(value is None for value in usage.values()) and (not isinstance(reason, str) or not reason):
            raise ValueError("unknown counters need an explicit reason")
        previous = self._usage[phase]
        counts = dict(usage) if previous is None else {
            key: None if previous[key] is None or usage[key] is None else previous[key] + usage[key]
            for key in RESOURCE_FIELDS
        }
        self._usage[phase] = counts
        if reason is not None:
            self._usage_reasons[phase] = reason
        if phase == "training" and self.budget is not None:
            for key, cap in (("objective_evaluations", self.budget.max_objective_evaluations),
                             ("shots", self.budget.max_shots)):
                if counts[key] is not None and counts[key] > cap:
                    raise ValueError("reported training usage exceeds the configured budget")

    def record_optimizer(self, result: OptimizerResult) -> None:
        if not isinstance(result, OptimizerResult) or any(result is previous for previous in self._optimizer_objects):
            raise ValueError("report each OptimizerResult exactly once")
        self._optimizer_objects.append(result)
        output = result.to_dict()
        self.outputs["optimizer"] = output
        self.outputs.setdefault("optimizer_attempts", []).append(output)
        self.record_usage("training", result.resources)

    def record_representation(self, data: FeatureData, *, fit: dict[str, Any] | None = None) -> None:
        checked = validate_representation(data, expected_ids=self.sample_ids)
        self.outputs["representation"] = {**_feature_identity(checked), "fit": None if fit is None else _json_copy(fit)}

    def record_graph(self, graph: WeightedGraph) -> None:
        checked = validate_graph_output(graph, self.sample_ids)
        self.outputs["graph"] = {"sample_ids": list(checked.sample_ids), "weights": checked.weights.tolist(),
                                 "construction": _json_copy(checked.construction)}

    def resource_record(self) -> dict[str, Any]:
        phases = {phase: {key: None for key in RESOURCE_FIELDS} if usage is None else dict(usage)
                  for phase, usage in self._usage.items()}
        total = {}
        for key in RESOURCE_FIELDS:
            values = [phases[phase][key] for phase in RESOURCE_PHASES]
            total[key] = None if any(value is None for value in values) else sum(values)
        return {**phases, "total": total,
                "unavailable": {phase: self._usage_reasons.get(phase, "adapter_did_not_report_usage")
                                for phase, usage in self._usage.items()
                                if usage is None or any(value is None for value in usage.values())}}


Pipeline = Callable[[FeatureData, RunTracker], SolverResult]


def prepare_representation(
    features: FeatureData, *, scaling: str | None, pca_components: int | None,
    input_metadata: dict[str, Any] | None,
) -> tuple[FeatureData, dict[str, Any]]:
    """Apply optional scaling and PCA to selected rows and return their fit metadata."""
    representation = validate_representation(features)
    fit = {"input_metadata": input_metadata, "scaler": None, "pca": None}
    if scaling is not None:
        scaler = fit_scaler(representation, scaling)
        representation = scaler.transform(representation)
        fit["scaler"] = scaler.to_dict()
    if pca_components is not None:
        pca = fit_pca(representation, pca_components)
        representation = pca.transform(representation)
        fit["pca"] = pca.to_dict()
    return representation, fit


def _representation_config(scaling, pca_components, input_metadata):
    """Validate and describe the preprocessing options shared by the three solvers."""
    if scaling not in (None, "zscore", "range"):
        raise ValueError("scaling must be None, zscore, or range")
    if pca_components is not None and (type(pca_components) is not int or pca_components < 1):
        raise ValueError("pca_components must be a positive integer or None")
    return {"scaling": scaling, "pca_components": pca_components,
            "fit_population": "selected_unlabeled_rows" if scaling is not None or pca_components is not None else "no_new_fit",
            "input_metadata": None if input_metadata is None else _json_copy(input_metadata)}


def _experiment_runner(evaluation_space, evaluation_labels):
    if evaluation_space is not None:
        from .evaluation import run_evaluated_experiment

        return run_evaluated_experiment, {"evaluation_space": evaluation_space, "evaluation_labels": evaluation_labels}
    if evaluation_labels is not None:
        raise ValueError("evaluation_labels require a shared evaluation_space")
    return run_experiment, {}


def _seconds(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
        raise ValueError("shared_setup_seconds must be finite and nonnegative")
    return float(value)


def run_experiment(
    pipeline: Pipeline, features: FeatureData, *, dataset: dict[str, Any],
    configuration: dict[str, Any], project_root: str | Path = ".",
    output_dir: str | Path | None = None, run_id: str | None = None,
    kind: str = "experiment", seeds: dict[str, int | None] | None = None,
    metrics: Mapping[str, Metric] | None = None, evaluation_features: FeatureData | None = None,
    evaluation_labels: EvaluationLabels | None = None, shared_setup_seconds: float = 0.,
    evaluation_metadata: dict[str, Any] | None = None,
) -> RunRecord:
    """Execute a pipeline, preserve regular execution errors, and save a fresh run.

    Configuration/input mistakes raise before execution. Algorithm failures become
    failed records. Export/I/O errors raise rather than claim a successful save.
    """
    root = Path(project_root).resolve()
    output = root / "results" if output_dir is None else Path(output_dir)
    if not output.is_absolute():
        output = root / output
    identifier = f"run-{uuid4().hex}" if run_id is None else run_id
    if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", identifier):
        raise ValueError("run_id must be a safe single directory name")
    if (output / identifier).exists():
        raise FileExistsError(output / identifier)
    if kind not in ("fixture", "experiment") or not callable(pipeline):
        raise ValueError("a supported run kind and callable pipeline are required")
    original = validate_representation(features)
    identity = _feature_identity(original)
    data_info = _json_copy(dataset)
    if not isinstance(data_info.get("id"), str) or not data_info["id"]:
        raise ValueError("dataset.id must identify the source dataset")
    if data_info.get("sha256") is not None and not re.fullmatch(r"[a-fA-F0-9]{64}", str(data_info["sha256"])):
        raise ValueError("source sha256 must be a full digest or null")
    data_info.update({key: identity[key] for key in ("input_sha256", "feature_names", "shape", "dtype")})
    config = _json_copy(configuration)
    seed_record = _json_copy(seeds or {})
    if any(value is not None and (type(value) is not int) for value in seed_record.values()):
        raise ValueError("seeds must be integer values or null")
    shared_setup = _seconds(shared_setup_seconds)
    budget_config = config.get("budget")
    budget = None if budget_config is None else OptimizationBudget(**budget_config)
    n_clusters = config.get("solver", {}).get("n_clusters", 2)
    if type(n_clusters) is not int or not 2 <= n_clusters <= len(original.sample_ids):
        raise ValueError("configured cluster count is incompatible with the observations")
    callbacks = dict(metrics or {})
    scoring_metadata = None if evaluation_metadata is None else _json_copy(evaluation_metadata)
    if any(not isinstance(name, str) or not name or not callable(callback) for name, callback in callbacks.items()):
        raise ValueError("metrics must map nonempty names to callables")
    tracker = RunTracker(original.sample_ids, budget)
    record = RunRecord(
        schema_version=RUN_RECORD_VERSION, kind=kind, run_id=identifier,
        code=code_provenance(root), dataset=data_info, sample_ids=list(original.sample_ids),
        configuration=config, seeds=seed_record, versions=software_versions(),
        outputs=tracker.outputs, validity={"valid": None, "reason": "solver_not_completed"},
        resources={}, timing={}, metrics={}, status="failed", failure_reason=None,
        reuse={"reused": False, "source_run_id": None, "cache_key": None},
    )
    started = datetime.now(timezone.utc).isoformat()
    begin = perf_counter()
    solver = None
    try:
        # Callbacks may mutate their input. Keep the recorded source array private.
        working = FeatureData(original.sample_ids, original.feature_names, original.X.copy())
        candidate = pipeline(working, tracker)
        try:
            solver = validate_solver_output(candidate, original.sample_ids, n_clusters=n_clusters)
        except ValueError:
            if isinstance(candidate, SolverResult):
                tracker.outputs["rejected_solver"] = candidate.to_dict()
            raise
        tracker.outputs["solver"] = solver.to_dict()
        tracker.outputs.pop("rejected_solver", None)
        record["status"] = solver.status
        record["failure_reason"] = solver.reason if solver.status == "failed" else None
        record["validity"] = {"valid": solver.valid, "reason": solver.reason}
    except Exception as exc:
        if isinstance(exc, ObjectiveFailure):
            # A failed request's delta is reported here, not again by the adapter.
            try:
                tracker.record_usage(tracker.failure_phase, exc.resources)
            except ValueError as budget_error:
                tracker.outputs["budget_error"] = str(budget_error)
        record["failure_reason"] = f"{type(exc).__name__}: {exc}"
        tracker.outputs["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        elapsed = perf_counter() - begin
        finished = datetime.now(timezone.utc).isoformat()
    record["resources"] = tracker.resource_record()
    record["timing"] = {"boundary": "preprocessing_to_partition_v1", "started_at_utc": started,
                         "finished_at_utc": finished, "measured_pipeline_seconds": elapsed,
                         "shared_setup_seconds": shared_setup, "end_to_end_seconds": elapsed + shared_setup,
                         "components_seconds": tracker.components_seconds,
                         "metrics_seconds": None, "diagnostic_seconds": None}
    metric_begin = perf_counter()
    _score_run(record, solver, original, callbacks, evaluation_features, evaluation_labels, scoring_metadata)
    record["timing"]["metrics_seconds"] = perf_counter() - metric_begin
    record["outputs"]["artifacts"] = {"directory": str(output / identifier),
                                       "files": ["input_features.csv", "record.csv", "summary.csv", "record.json"]}
    validated = validate_run_record(record)
    _save_validated_run(validated, original, output)
    return validated


def _score_run(record, solver, original, callbacks, evaluation_features, evaluation_labels, scoring_metadata):
    """Align evaluation inputs after clustering and keep reasons for missing scores."""
    from .evaluation import align_features, align_reference_labels, partition_diagnostics

    outputs = record["outputs"]
    outputs["partition"] = partition_diagnostics(solver)
    scoring = None
    aligned_labels = None
    evaluation_error = None
    reference_error = None
    evaluation_output = {"space": scoring_metadata, "reference_labels": None}
    if evaluation_features is not None:
        try:
            scoring = align_features(evaluation_features, original.sample_ids)
            evaluation_output.update({**_feature_identity(scoring), "X": scoring.X.tolist()})
        except Exception as exc:
            evaluation_error = f"{type(exc).__name__}: {exc}"
            outputs["evaluation_error"] = evaluation_error
    if evaluation_labels is not None:
        try:
            aligned_labels = align_reference_labels(evaluation_labels, original.sample_ids)
            evaluation_output["reference_labels"] = {
                "sample_ids": list(aligned_labels.sample_ids), "diagnosis": list(aligned_labels.diagnosis)}
        except Exception as exc:
            reference_error = f"{type(exc).__name__}: {exc}"
            outputs["evaluation_reference_error"] = reference_error
    if evaluation_features is not None or evaluation_labels is not None:
        outputs["evaluation"] = evaluation_output
    metric_names = sorted({"silhouette", "ari", *callbacks})
    for name in metric_names:
        result = {"value": None, "reason": "not_configured"}
        if name in callbacks:
            if solver is None or not solver.valid:
                result["reason"] = "invalid_or_failed_partition"
            elif name != "ari" and evaluation_features is None:
                result["reason"] = "evaluation_features_not_supplied"
            elif name != "ari" and evaluation_error is not None:
                result["reason"] = evaluation_error
            elif name == "ari" and reference_error is not None:
                result["reason"] = reference_error
            else:
                try:
                    # ARI only consumes labels and remains independent of geometry.
                    callback_features = original if name == "ari" and scoring is None else scoring
                    independent = FeatureData(callback_features.sample_ids, callback_features.feature_names,
                                              callback_features.X.copy())
                    score = callbacks[name](independent, solver, aligned_labels)
                    if isinstance(score, (bool, np.bool_)) or not isinstance(score, Real) or not np.isfinite(score):
                        raise ValueError("metric returned a nonfinite or nonnumeric score")
                    result = {"value": float(score), "reason": None}
                except MetricUnavailable as exc:
                    result["reason"] = str(exc)
                except Exception as exc:
                    result["reason"] = f"{type(exc).__name__}: {exc}"
        record["metrics"][name] = result


def load_configuration(path: str | Path) -> dict[str, Any]:
    return _json_copy(json.loads(Path(path).read_text(encoding="utf-8")))


def run_fixture_experiment(
    configuration: dict[str, Any], *, project_root: str | Path = ".",
    output_dir: str | Path | None = None, run_id: str | None = None,
) -> RunRecord:
    """Run the #10 stand-ins with real provenance, timing, and artifact writes."""
    from .fixtures import feature_fixture, graph_fixture, objective_fixture, optimizer_fixture, solver_fixture

    config = _json_copy(configuration)
    expected = {"config_version", "name", "kind", "representation", "graph", "objective", "optimizer",
                "solver", "budget", "execution", "seeds"}
    if set(config) != expected or type(config["config_version"]) is not int or config["config_version"] != 1:
        raise ValueError("unsupported or incomplete fixture configuration")
    spec, objective = objective_fixture()
    fixed = {"kind": "fixture", "representation": {"kind": "identity_fixture", "fit": None},
             "graph": {"method": "fixed_fixture_graph", "fixture_version": 1},
             "objective": spec.to_dict(),
             "execution": {"mode": "classical_fixture", "backend": None, "noise": None},
             "seeds": {name: None for name in ("subset", "initialization", "optimizer", "compilation",
                                               "training_shots", "final_shots")}}
    if any(config[key] != value for key, value in fixed.items()):
        raise ValueError("fixture settings cannot claim a real algorithm or noise execution")
    if not isinstance(config["name"], str) or not config["name"]:
        raise ValueError("configuration name is required")
    if set(config["optimizer"]) != {"name", "initial_parameters"} or config["optimizer"]["name"] != "fixture_no_search":
        raise ValueError("only the no-search fixture optimizer is supported here")
    theta = spec.validate_parameters(config["optimizer"]["initial_parameters"])
    if set(config["solver"]) != {"name", "n_clusters", "outcome"} or config["solver"]["name"] != "fixture":
        raise ValueError("unknown fixture solver configuration")
    if config["solver"]["n_clusters"] != 2 or config["solver"]["outcome"] not in ("valid", "invalid", "failed"):
        raise ValueError("fixture solver needs two clusters and a declared outcome")
    budget = OptimizationBudget(**config["budget"])

    def pipeline(features: FeatureData, tracker: RunTracker) -> SolverResult:
        with tracker.stage("preprocessing"):
            representation = validate_representation(features)
            tracker.record_representation(representation)
        with tracker.stage("graph"):
            graph = graph_fixture(representation)
            tracker.record_graph(graph)
        with tracker.stage("optimization"):
            result = optimizer_fixture(objective, theta, spec=spec, budget=budget)
            tracker.record_optimizer(result)
        with tracker.stage("decoding", phase="final"):
            tracker.record_usage("final", ResourceUsage())
            return solver_fixture(graph, outcome=config["solver"]["outcome"])

    return run_experiment(pipeline, feature_fixture(), dataset={"id": "synthetic-four-points-v1",
                          "sha256": None, "source": "fixtures.feature_fixture"},
                          configuration=config, seeds=config["seeds"], kind="fixture",
                          project_root=project_root, output_dir=output_dir, run_id=run_id)
