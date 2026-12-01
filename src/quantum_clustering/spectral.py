"""Ng-Jordan-Weiss spectral clustering on a ``WeightedGraph`` (Issue #14).

Steps (Ng, Jordan and Weiss, 2001; reviewed in the project's literature review):

1. **Graph normalization.** Degrees ``d_i = sum_j w_ij``; normalized affinity
   ``M = D^{-1/2} W D^{-1/2}`` (equivalently ``L_sym = I - M``).
2. **Eigenvector selection.** Keep the ``n_components`` eigenvectors of ``M`` with the
   **largest** eigenvalues (the smallest of ``L_sym``). Default: ``n_components = n_clusters``.
3. **Row normalization.** Scale each sample's row of that ``(n, n_components)`` matrix to
   unit Euclidean length.
4. **Final clustering.** Direct K-Means (``kmeans.fit_kmeans``) on the normalized rows.

This is a *comparison baseline*. Its K-Means step minimizes squared distance in the
spectral embedding; it does **not** optimize the QAOA similarity-cut + balance objective,
so ``SolverResult.objective_value`` is left ``None``.

The embedding is not PCA: PCA diagonalizes a ``(features x features)`` covariance of
coordinates; this diagonalizes an ``(n x n)`` matrix of sample-to-sample similarities.

Handling of degenerate inputs (never silently repaired):

* **Isolated vertices** (degree 0): ``D^{-1/2}`` is undefined. ``on_isolated="fail"`` returns a
  completed, unlabeled result with an explicit reason; ``"error"`` raises ``SpectralInputError``.
* **Disconnected graphs** are allowed. Eigenvalue 1 then repeats once per component; when the
  kept eigenvalues are not separated from the next one, the basis inside that eigenspace is
  arbitrary and ``eigenspace_ambiguous`` is recorded.
* **Zero embedding rows** (row norm <= ``ZERO_ROW_TOLERANCE``) cannot be normalized:
  ``on_zero_row="fail"`` returns an unlabeled result, ``"error"`` raises.
* **Small samples**: ``n_clusters`` and ``n_components`` must not exceed ``n``; too few distinct
  embedding rows give the same explained invalid output as direct K-Means.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .data import EvaluationLabels, FeatureData
from .experiments import RunTracker, run_experiment
from .graphs import GraphConfig, build_similarity_graph, connected_components
from .interfaces import ResourceUsage, RunRecord, SolverResult, WeightedGraph, _json_copy, validate_representation
from .kmeans import KMeansConfig, KMeansFit, fit_kmeans

if TYPE_CHECKING:
    from .evaluation import EvaluationSpace

SPECTRAL_VERSION = 1
ZERO_ROW_TOLERANCE = 1e-12
EIGENGAP_TOLERANCE = 1e-8
POLICIES = ("fail", "error")


class SpectralInputError(ValueError):
    """Raised when a configured ``error`` policy meets isolated vertices or zero rows."""


@dataclass(frozen=True)
class SpectralConfig:
    """Explicit settings. ``kmeans.n_clusters`` must equal ``n_clusters``."""

    n_clusters: int = 2
    n_components: int | None = None
    on_isolated: Literal["fail", "error"] = "fail"
    on_zero_row: Literal["fail", "error"] = "fail"
    kmeans: KMeansConfig = field(default_factory=KMeansConfig)

    def __post_init__(self) -> None:
        for name, minimum in (("n_clusters", 2), ("n_components", 1)):
            value = getattr(self, name)
            if name == "n_components" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            object.__setattr__(self, name, int(value))
        for name in ("on_isolated", "on_zero_row"):
            if getattr(self, name) not in POLICIES:
                raise ValueError(f"{name} must be one of {POLICIES}")
        if not isinstance(self.kmeans, KMeansConfig):
            raise ValueError("kmeans must be KMeansConfig")
        if self.kmeans.n_clusters != self.n_clusters:
            raise ValueError("kmeans.n_clusters must equal n_clusters")

    @property
    def retained_dimension(self) -> int:
        return self.n_clusters if self.n_components is None else self.n_components

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "kmeans": self.kmeans.to_dict(),
                "retained_dimension": self.retained_dimension}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> SpectralConfig:
        if not isinstance(values, dict):
            raise ValueError("spectral configuration must be a JSON object")
        values = dict(values)
        values.pop("retained_dimension", None)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown spectral settings: {sorted(unknown)}")
        if "kmeans" in values:
            values["kmeans"] = KMeansConfig(**values["kmeans"])
        return cls(**values)


@dataclass(frozen=True)
class SpectralEmbedding:
    """Selected eigenpairs of ``D^{-1/2} W D^{-1/2}``, largest eigenvalue first."""

    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64]
    next_eigenvalue: float | None
    eigengap: float | None

    @property
    def eigenspace_ambiguous(self) -> bool:
        return self.eigengap is not None and self.eigengap <= EIGENGAP_TOLERANCE


def normalized_affinity(weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """``D^{-1/2} W D^{-1/2}``; requires every degree to be positive."""
    w = np.asarray(weights, dtype=np.float64)
    degrees = w.sum(axis=1)
    if np.any(degrees <= 0):
        raise SpectralInputError("normalization needs positive degrees (isolated vertex present)")
    scale = 1.0 / np.sqrt(degrees)
    m = scale[:, None] * w * scale[None, :]
    return (m + m.T) / 2


def spectral_embedding(weights: NDArray[np.float64], n_components: int) -> SpectralEmbedding:
    """Leading eigenvectors of the normalized affinity, with a deterministic sign.

    Each eigenvector is an arbitrary-sign unit vector; it is flipped so its largest-magnitude
    entry is positive. Row normalization and K-Means do not depend on this choice, nor on
    any rotation within the retained eigenspace when the eigengap is positive.
    """
    m = normalized_affinity(weights)
    n = m.shape[0]
    if not 1 <= n_components <= n:
        raise ValueError("n_components must be between 1 and the sample count")
    values, vectors = np.linalg.eigh(m)
    values, vectors = values[::-1], vectors[:, ::-1]
    kept = vectors[:, :n_components].copy()
    pivots = np.argmax(np.abs(kept), axis=0)
    kept *= np.where(kept[pivots, np.arange(n_components)] < 0, -1.0, 1.0)
    next_value = float(values[n_components]) if n_components < n else None
    gap = None if next_value is None else float(values[n_components - 1] - next_value)
    selected = values[:n_components].copy()
    selected.setflags(write=False)
    kept.setflags(write=False)
    return SpectralEmbedding(selected, kept, next_value, gap)


def normalize_rows(embedding: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Unit-length rows and a mask of rows too small to normalize (left as zeros)."""
    u = np.asarray(embedding, dtype=np.float64)
    norms = np.linalg.norm(u, axis=1)
    zero = norms <= ZERO_ROW_TOLERANCE
    out = np.zeros_like(u)
    out[~zero] = u[~zero] / norms[~zero, None]
    return out, zero


@dataclass(frozen=True)
class SpectralFit:
    solver_result: SolverResult
    config: SpectralConfig
    embedding: SpectralEmbedding | None
    row_normalized: NDArray[np.float64] | None
    n_graph_components: int
    isolated_sample_ids: tuple[str, ...]
    zero_row_sample_ids: tuple[str, ...]
    kmeans_fit: KMeansFit | None
    termination_reason: str
    total_seconds: float

    def to_dict(self) -> dict[str, Any]:
        e = self.embedding
        return {
            "method": "spectral_clustering_njw", "version": SPECTRAL_VERSION,
            "configuration": self.config.to_dict(),
            "steps": {"graph_matrix": "D^-1/2 W D^-1/2 (symmetric normalized affinity)",
                      "eigenvectors": "largest eigenvalues, numpy.linalg.eigh",
                      "sign": "largest-magnitude entry positive",
                      "row_normalization": "unit euclidean norm per sample",
                      "final_clustering": "direct k-means on normalized rows"},
            "solver": self.solver_result.to_dict(),
            "eigenvalues": None if e is None else e.eigenvalues.tolist(),
            "next_eigenvalue": None if e is None else e.next_eigenvalue,
            "eigengap": None if e is None else e.eigengap,
            "eigenspace_ambiguous": None if e is None else e.eigenspace_ambiguous,
            "n_graph_components": self.n_graph_components,
            "isolated_sample_ids": list(self.isolated_sample_ids),
            "zero_row_sample_ids": list(self.zero_row_sample_ids),
            "kmeans": None if self.kmeans_fit is None else self.kmeans_fit.to_dict(),
            "cost_name": "within_cluster_squared_euclidean_distance",
            "cost_space": "row_normalized_spectral_embedding",
            "optimizes_qaoa_objective": False,
            "termination_reason": self.termination_reason,
            "total_seconds": self.total_seconds,
        }


def fit_spectral(graph: WeightedGraph, *, config: SpectralConfig | None = None) -> SpectralFit:
    """Cluster a graph's vertices; sample IDs and their order are preserved.

    Precondition mistakes (wrong types, more clusters or components than samples) raise
    ``ValueError``. Configured ``error`` policies raise ``SpectralInputError``. Otherwise
    unusable inputs return a completed, unlabeled result with an explicit reason.
    """
    begin = perf_counter()
    config = SpectralConfig() if config is None else config
    if not isinstance(config, SpectralConfig):
        raise ValueError("config must be SpectralConfig")
    if not isinstance(graph, WeightedGraph):
        raise ValueError("graph must be WeightedGraph")
    ids, w = graph.sample_ids, graph.weights
    n = len(ids)
    if config.n_clusters > n:
        raise ValueError("n_clusters cannot exceed the sample count")
    r = config.retained_dimension
    if r > n:
        raise ValueError("n_components cannot exceed the sample count")
    n_parts = len(connected_components(w))

    def unlabeled(reason, termination, embedding=None, isolated=(), zero=()):
        result = SolverResult(ids, None, "completed", config.n_clusters, reason=reason)
        return SpectralFit(result, config, embedding, None, n_parts, isolated, zero, None,
                           termination, perf_counter() - begin)

    isolated = tuple(ids[i] for i in np.flatnonzero(w.sum(axis=1) == 0))
    if isolated:
        if config.on_isolated == "error":
            raise SpectralInputError(f"isolated vertices have zero degree: {list(isolated)}")
        return unlabeled("isolated_vertices_degree_zero", "not_fitted_isolated_vertices", isolated=isolated)

    embedding = spectral_embedding(w, r)
    rows, zero_mask = normalize_rows(embedding.eigenvectors)
    zero = tuple(ids[i] for i in np.flatnonzero(zero_mask))
    if zero:
        if config.on_zero_row == "error":
            raise SpectralInputError(f"zero embedding rows cannot be normalized: {list(zero)}")
        return unlabeled("zero_embedding_rows", "not_fitted_zero_embedding_rows", embedding, zero=zero)
    rows.setflags(write=False)

    coordinates = FeatureData(ids, tuple(f"spectral_{k + 1}" for k in range(r)), rows)
    km = fit_kmeans(coordinates, config=config.kmeans)
    base = km.solver_result
    # The K-Means cost lives in embedding space; it is kept in the K-Means record only.
    result = SolverResult(ids, base.labels, base.status, config.n_clusters, reason=base.reason)
    return SpectralFit(result, config, embedding, rows, n_parts, (), (), km,
                       km.termination_reason, perf_counter() - begin)


def solve_spectral(graph: WeightedGraph, *, config: SpectralConfig | None = None) -> SolverResult:
    """``Solver``-compatible output; bind config with ``functools.partial`` if desired."""
    return fit_spectral(graph, config=config).solver_result


def run_spectral_experiment(
    features: FeatureData, *, dataset: dict[str, Any], graph_config: GraphConfig | None = None,
    config: SpectralConfig | None = None, scaling: str | None = None, pca_components: int | None = None,
    representation_metadata: dict[str, Any] | None = None,
    evaluation_space: EvaluationSpace | None = None, evaluation_labels: EvaluationLabels | None = None,
    project_root: str | Path = ".", output_dir: str | Path | None = None,
    run_id: str | None = None, kind: str = "experiment", shared_setup_seconds: float = 0.,
) -> RunRecord:
    """Record preprocessing -> similarity graph -> spectral clustering as one run.

    Mirrors ``run_kmeans_experiment``: optional scaling/PCA fit the selected unlabeled rows.
    """
    from .pca import fit_pca
    from .preprocessing import fit_scaler

    graph_config = GraphConfig() if graph_config is None else graph_config
    config = SpectralConfig() if config is None else config
    if not isinstance(graph_config, GraphConfig) or not isinstance(config, SpectralConfig):
        raise ValueError("graph_config must be GraphConfig and config SpectralConfig")
    runner = run_experiment
    evaluation_options = {}
    if evaluation_space is not None:
        from .evaluation import run_evaluated_experiment

        runner = run_evaluated_experiment
        evaluation_options = {"evaluation_space": evaluation_space, "evaluation_labels": evaluation_labels}
    elif evaluation_labels is not None:
        raise ValueError("evaluation_labels require a shared evaluation_space")
    if scaling not in (None, "zscore", "range"):
        raise ValueError("scaling must be None, zscore, or range")
    if pca_components is not None and (type(pca_components) is not int or pca_components < 1):
        raise ValueError("pca_components must be a positive integer or None")
    metadata = None if representation_metadata is None else _json_copy(representation_metadata)
    configuration = {
        "method": "spectral_clustering_njw",
        "solver": {"name": "spectral", "n_clusters": config.n_clusters},
        "spectral": config.to_dict(),
        "representation": {"scaling": scaling, "pca_components": pca_components,
                           "fit_population": ("selected_unlabeled_rows" if scaling is not None or pca_components is not None
                                              else "no_new_fit"),
                           "input_metadata": metadata},
        "graph": graph_config.to_dict(),
        "objective": {"name": "within_cluster_squared_euclidean_distance", "direction": "minimize",
                      "space": "row_normalized_spectral_embedding", "optimizes_qaoa_objective": False},
        "optimizer": None, "budget": None,
        "execution": {"mode": "classical", "backend": "numpy.linalg.eigh + scikit-learn", "noise": None,
                      "n_threads": config.kmeans.n_threads},
    }

    def pipeline(data: FeatureData, tracker: RunTracker) -> SolverResult:
        with tracker.stage("preprocessing"):
            representation = validate_representation(data)
            fit = {"input_metadata": metadata, "scaler": None, "pca": None}
            if scaling is not None:
                scaler = fit_scaler(representation, scaling)
                representation = scaler.transform(representation)
                fit["scaler"] = scaler.to_dict()
            if pca_components is not None:
                pca = fit_pca(representation, pca_components)
                representation = pca.transform(representation)
                fit["pca"] = pca.to_dict()
            tracker.record_representation(representation, fit=fit)
        with tracker.stage("graph"):
            graph = build_similarity_graph(representation, graph_config, representation_metadata=fit)
            tracker.record_graph(graph)
        with tracker.stage("clustering"):
            fitted = fit_spectral(graph, config=config)
            tracker.outputs["spectral"] = fitted.to_dict()
            no_fit = (fitted.kmeans_fit is None or
                      fitted.kmeans_fit.termination_reason == "not_fitted_insufficient_distinct_samples")
            tracker.record_partial_usage("training", {
                "objective_evaluations": 0 if no_fit else None,
                "circuit_executions": 0, "shots": 0, "gradient_evaluations": 0,
            }, reason=None if no_fit else "scikit-learn does not expose total internal SSE evaluations across starts")
            tracker.record_usage("final", ResourceUsage())
            return fitted.solver_result

    return runner(pipeline, features, dataset=dataset, configuration=configuration,
                  seeds={"kmeans_initialization": config.kmeans.random_state}, kind=kind,
                  project_root=project_root, output_dir=output_dir, run_id=run_id,
                  shared_setup_seconds=shared_setup_seconds, **evaluation_options)
