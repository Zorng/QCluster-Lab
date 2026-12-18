"""Shared-space clustering quality, external labels, and explicit availability."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from numbers import Real
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .data import EvaluationLabels, FeatureData
from .interfaces import RunRecord, SolverResult, _json_copy, validate_representation
from .preprocessing import FittedScaler, fit_scaler
from .run_records import feature_identity, validate_run_record


@dataclass(frozen=True)
class MetricResult:
    value: float | None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.value is None:
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("unavailable metric needs a reason")
        elif (isinstance(self.value, (bool, np.bool_)) or not isinstance(self.value, Real)
              or not np.isfinite(self.value) or self.reason is not None):
            raise ValueError("available metric needs a finite score and no reason")
        else:
            object.__setattr__(self, "value", float(self.value))

    @property
    def status(self) -> str:
        return "available" if self.value is not None else "unavailable"

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class EvaluationSpace:
    """Scaled original columns and the scaler used for all matched methods."""

    features: FeatureData
    scaler: FittedScaler

    def __post_init__(self) -> None:
        checked = validate_representation(self.features)
        self.scaler._check()
        if checked.feature_names != self.scaler.kept_features:
            raise ValueError("evaluation columns must match the fitted original-feature scaler")
        checked.X.flags.writeable = False
        object.__setattr__(self, "features", checked)

    def to_dict(self) -> dict[str, Any]:
        return {"name": "scaled_original_features", "distance": "euclidean", "sampling": "all_selected_rows",
                "identity": feature_identity(self.features), "scaler": self.scaler.to_dict()}


def prepare_evaluation_space(
    fit_features: FeatureData, *, method: str = "zscore", evaluation_features: FeatureData | None = None,
) -> EvaluationSpace:
    """Fit once without diagnoses; optionally score another population with that fit.

    Call this on original feature columns, before PCA/embedding. Supplying PCA
    columns as original inputs would misdescribe the study and is the caller's error.
    """
    fit = validate_representation(fit_features)
    scaler = fit_scaler(fit, method)
    target = fit if evaluation_features is None else validate_representation(evaluation_features)
    return EvaluationSpace(scaler.transform(target), scaler)


def _ids(values: tuple[str, ...]) -> tuple[str, ...]:
    ids = tuple(values)
    if not ids or any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("sample_ids_must_be_unique_nonempty_strings")
    return ids


def align_features(features: FeatureData, sample_ids: tuple[str, ...]) -> FeatureData:
    """Reorder a complete scoring subset; never silently intersect populations."""
    checked = validate_representation(features)
    ids = _ids(sample_ids)
    if ids == checked.sample_ids:
        return checked
    if set(ids) != set(checked.sample_ids):
        raise ValueError("evaluation_sample_ids_mismatch")
    positions = {sample_id: i for i, sample_id in enumerate(checked.sample_ids)}
    return FeatureData(ids, checked.feature_names, checked.X[[positions[sample_id] for sample_id in ids]])


def align_reference_labels(labels: EvaluationLabels, sample_ids: tuple[str, ...]) -> EvaluationLabels:
    """Validate reference IDs/coding, then select/reorder required IDs from the pool."""
    if not isinstance(labels, EvaluationLabels):
        raise ValueError("reference_labels_must_be_EvaluationLabels")
    ids = _ids(sample_ids)
    reference_ids = _ids(labels.sample_ids)
    if len(reference_ids) != len(labels.diagnosis):
        raise ValueError("reference_label_length_mismatch")
    if any(not isinstance(value, str) or not value for value in labels.diagnosis):
        raise ValueError("reference_labels_must_be_nonempty_strings")
    lookup = dict(zip(reference_ids, labels.diagnosis))
    if not set(ids).issubset(lookup):
        raise ValueError("reference_labels_missing_sample_ids")
    return EvaluationLabels(ids, tuple(lookup[sample_id] for sample_id in ids))


def partition_diagnostics(result: SolverResult | None) -> dict[str, Any]:
    """Keep solver validity distinct from admissibility for headline quality."""
    if result is not None and not isinstance(result, SolverResult):
        raise ValueError("expected SolverResult or None")
    sizes = None if result is None or result.labels is None else dict(sorted(Counter(result.labels).items()))
    observed = None if sizes is None else len(sizes)
    n = None if result is None else len(result.sample_ids)
    if result is None:
        reason = "solver_not_completed"
    elif result.status == "failed":
        reason = "solver_failed"
    elif result.labels is None:
        reason = result.reason or "missing_cluster_labels"
    elif observed == 1:
        reason = "single_group_partition"
    elif observed == n:
        reason = "all_singleton_partition"
    elif not result.valid:
        reason = result.reason or "requested_cluster_count_mismatch"
    else:
        reason = None
    return {"valid": reason is None, "solver_valid": False if result is None else result.valid,
            "reason": reason, "n_samples": n, "requested_clusters": None if result is None else result.n_clusters,
            "observed_clusters": observed,
            "cluster_sizes": None if sizes is None else {str(label): count for label, count in sizes.items()},
            "singleton_count": None if sizes is None else sum(count == 1 for count in sizes.values())}


def evaluate_silhouette(features: FeatureData, result: SolverResult) -> MetricResult:
    """Euclidean score in explicitly supplied geometry; primary callers use the shared space."""
    diagnostic = partition_diagnostics(result)
    if not diagnostic["valid"]:
        return MetricResult(None, diagnostic["reason"])
    try:
        aligned = align_features(features, result.sample_ids)
        score = float(silhouette_score(aligned.X, result.labels, metric="euclidean", sample_size=None))
        return MetricResult(score)
    except (ValueError, TypeError, FloatingPointError) as exc:
        return MetricResult(None, f"{type(exc).__name__}: {exc}")


def evaluate_ari(result: SolverResult, reference_labels: EvaluationLabels | None) -> MetricResult:
    """External evaluation only; task-invalid outputs are excluded by project policy."""
    diagnostic = partition_diagnostics(result)
    if not diagnostic["valid"]:
        return MetricResult(None, f"invalid_partition_not_scored: {diagnostic['reason']}")
    if reference_labels is None:
        return MetricResult(None, "reference_labels_not_supplied")
    try:
        aligned = align_reference_labels(reference_labels, result.sample_ids)
        # Degenerate reference conventions are explicit, not evidence of recovered classes.
        reference_groups = len(set(aligned.diagnosis))
        if reference_groups < 2:
            return MetricResult(None, "single_class_reference_not_scored")
        if reference_groups == len(aligned.diagnosis):
            return MetricResult(None, "all_singleton_reference_not_scored")
        return MetricResult(float(adjusted_rand_score(aligned.diagnosis, result.labels)))
    except (ValueError, TypeError, FloatingPointError) as exc:
        return MetricResult(None, f"{type(exc).__name__}: {exc}")


def evaluate_clustering(
    space: EvaluationSpace, result: SolverResult, reference_labels: EvaluationLabels | None = None,
) -> dict[str, Any]:
    """Score a partition without fitting/tuning a solver or inventing its runtime."""
    if not isinstance(space, EvaluationSpace):
        raise ValueError("primary evaluation requires a prepared EvaluationSpace")
    return {"space": space.to_dict(), "partition": partition_diagnostics(result),
            "metrics": {"silhouette": evaluate_silhouette(space.features, result).to_dict(),
                        "ari": evaluate_ari(result, reference_labels).to_dict()}}


def primary_metric_callbacks() -> dict[str, Any]:
    """Adapt explicit metric results to the existing runner callback contract."""
    from .experiments import MetricUnavailable

    def require(score: MetricResult) -> float:
        if score.value is None:
            raise MetricUnavailable(score.reason)
        return score.value

    def silhouette(features, result, references):
        return require(evaluate_silhouette(features, result))

    def ari(features, result, references):
        return require(evaluate_ari(result, references))

    return {"silhouette": silhouette, "ari": ari}


def run_evaluated_experiment(
    pipeline, features: FeatureData, *, evaluation_space: EvaluationSpace,
    evaluation_labels: EvaluationLabels | None = None, dataset: dict[str, Any],
    configuration: dict[str, Any], **run_options,
) -> RunRecord:
    """Use Issue #11's runner with documented shared-space primary metrics."""
    from .experiments import run_experiment

    if not isinstance(evaluation_space, EvaluationSpace):
        raise ValueError("evaluation_space must be EvaluationSpace")
    if {"metrics", "evaluation_features", "evaluation_metadata"} & run_options.keys():
        raise ValueError("primary evaluation supplies its own metrics and scoring space")
    config = _json_copy(configuration)
    metadata = evaluation_space.to_dict()
    if "evaluation" in config and config["evaluation"] != metadata:
        raise ValueError("configuration has conflicting evaluation metadata")
    config["evaluation"] = metadata
    return run_experiment(pipeline, features, dataset=dataset, configuration=config,
                          metrics=primary_metric_callbacks(), evaluation_features=evaluation_space.features,
                          evaluation_labels=evaluation_labels, evaluation_metadata=metadata, **run_options)


def summarize_evaluation_runs(records: Iterable[RunRecord]) -> dict[str, Any]:
    """Attempt counts and metric availability, without averaging incomparable spaces."""
    runs = [validate_run_record(record) for record in records]
    if len({record["run_id"] for record in runs}) != len(runs):
        raise ValueError("duplicate_run_ids")
    total = len(runs)
    failed = sum(record["status"] == "failed" for record in runs)
    invalid = sum(record["status"] == "completed" and not record["outputs"].get(
        "partition", {"valid": record["validity"]["valid"]})["valid"] for record in runs)
    names = sorted({"silhouette", "ari", *(name for record in runs for name in record["metrics"])})
    return {"total_attempts": total, "valid_completed": total - failed - invalid,
            "invalid_completed": invalid, "failed": failed,
            "invalid_frequency": None if not total else invalid / total,
            "failure_frequency": None if not total else failed / total,
            "unusable_frequency": None if not total else (invalid + failed) / total,
            "denominator": "all_attempts", "metrics": {
                name: {"available_runs": sum(record["metrics"].get(name, {}).get("value") is not None for record in runs),
                       "unavailable_runs": sum(record["metrics"].get(name, {}).get("value") is None for record in runs)}
                for name in names}}
