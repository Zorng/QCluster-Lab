"""Label-free similarity graphs from feature coordinates (Issue #13).

Two reviewed constructions are offered, both using the RBF (Gaussian) similarity
``w_ij = exp(-d_ij**2 / (2 * sigma**2))`` of the Euclidean distance ``d_ij``:

* ``full_rbf``: every distinct pair is a candidate edge.
* ``knn_rbf``: only nearest-neighbour pairs are candidates, symmetrized by
  ``union`` (i lists j OR j lists i) or ``mutual`` (both list each other).

Distances are never stored as weights: a larger weight always means more similar.
The diagonal is zero (no self-loops). Isolated vertices and disconnected graphs
are recorded and, if requested, rejected; edges are never added and samples are
never dropped. Only ``FeatureData`` is accepted, so diagnosis labels cannot enter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .data import FeatureData
from .interfaces import GraphBuilder, WeightedGraph, _json_copy, validate_representation

GRAPH_BUILDER_VERSION = 1
GRAPH_KINDS = ("full_rbf", "knn_rbf")
SYMMETRIZATIONS = ("union", "mutual")
SIGMA_RULES = ("median_pairwise_distance",)
POLICIES = ("record", "error")


class GraphConnectivityError(ValueError):
    """Raised when a configuration asks to reject isolated or disconnected graphs."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class GraphConfig:
    """Explicit, JSON-compatible graph settings; nothing is inferred from labels.

    ``sigma`` is either a positive finite number or ``"median_pairwise_distance"``,
    a label-free rule resolved from the representation and recorded as a number.
    ``n_neighbors`` and ``symmetrization`` are required for ``knn_rbf`` only.
    """

    kind: Literal["full_rbf", "knn_rbf"] = "full_rbf"
    sigma: float | str = "median_pairwise_distance"
    n_neighbors: int | None = None
    symmetrization: Literal["union", "mutual"] | None = None
    on_isolated: Literal["record", "error"] = "record"
    on_disconnected: Literal["record", "error"] = "record"

    def __post_init__(self) -> None:
        if self.kind not in GRAPH_KINDS:
            raise ValueError(f"kind must be one of {GRAPH_KINDS}")
        if isinstance(self.sigma, str):
            if self.sigma not in SIGMA_RULES:
                raise ValueError(f"sigma rule must be one of {SIGMA_RULES}")
        else:
            object.__setattr__(self, "sigma", _positive_width(self.sigma))
        if self.kind == "knn_rbf":
            if (isinstance(self.n_neighbors, bool) or not isinstance(self.n_neighbors, Integral)
                    or self.n_neighbors < 1):
                raise ValueError("knn_rbf needs an integer n_neighbors >= 1")
            object.__setattr__(self, "n_neighbors", int(self.n_neighbors))
            if self.symmetrization not in SYMMETRIZATIONS:
                raise ValueError(f"knn_rbf needs symmetrization in {SYMMETRIZATIONS}")
        elif self.n_neighbors is not None or self.symmetrization is not None:
            raise ValueError("full_rbf uses every pair: set n_neighbors and symmetrization to None")
        for name in ("on_isolated", "on_disconnected"):
            if getattr(self, name) not in POLICIES:
                raise ValueError(f"{name} must be one of {POLICIES}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> GraphConfig:
        if not isinstance(values, dict):
            raise ValueError("graph configuration must be a JSON object")
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown graph settings: {sorted(unknown)}")
        return cls(**values)


def _positive_width(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError("sigma must be a positive finite number")
    return float(value)


def pairwise_squared_distances(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exactly symmetric squared Euclidean distances with a zero diagonal.

    Each row is computed from coordinate differences (not the |a|^2+|b|^2-2ab
    expansion, which can give small negative values), and the upper triangle is
    mirrored so that ``d[i, j] == d[j, i]`` holds exactly.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    squared = np.empty((n, n), dtype=np.float64)
    with np.errstate(over="ignore"):
        for i in range(n):
            difference = x - x[i]
            squared[i] = np.einsum("ij,ij->i", difference, difference)
    if not np.isfinite(squared).all():
        raise ValueError("coordinate differences overflow; rescale the representation")
    upper = np.triu(squared, 1)
    return upper + upper.T


def median_pairwise_distance(squared: NDArray[np.float64]) -> float:
    """Median Euclidean distance over distinct pairs i < j with positive distance.

    Zero distances (duplicate coordinates) are excluded so that duplicates cannot
    force a zero width. At least one positive distance is required.
    """
    values = squared[np.triu_indices(squared.shape[0], 1)]
    values = values[values > 0]
    if values.size == 0:
        raise ValueError("median sigma is undefined: all samples have identical coordinates")
    return float(np.median(np.sqrt(values)))


def rbf_similarity(squared: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    """RBF similarities in [0, 1] for squared distances; may underflow to exactly 0."""
    sigma = _positive_width(sigma)
    with np.errstate(under="ignore"):
        return np.exp(-np.asarray(squared, dtype=np.float64) / (2.0 * sigma * sigma))


def knn_mask(squared: NDArray[np.float64], n_neighbors: int) -> tuple[NDArray[np.bool_], NDArray[np.int64]]:
    """Directed neighbour lists with an order-independent tie rule.

    Vertex i lists every j != i whose distance is <= its k-th smallest distance,
    so all points tied at the boundary are included and row order cannot decide
    a tie. Returns the boolean list matrix and each vertex's list length (>= k).
    """
    n = squared.shape[0]
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, Integral) or not 1 <= n_neighbors <= n - 1:
        raise ValueError(f"n_neighbors must be an integer between 1 and n - 1 = {n - 1}")
    others = squared.copy()
    np.fill_diagonal(others, np.inf)
    kth = np.partition(others, n_neighbors - 1, axis=1)[:, n_neighbors - 1]
    mask = others <= kth[:, None]
    return mask, mask.sum(axis=1).astype(np.int64)


def connected_components(weights: NDArray[np.float64]) -> list[list[int]]:
    """Components of the positive-weight graph, each sorted, ordered by first vertex."""
    adjacency = np.asarray(weights) > 0
    n = adjacency.shape[0]
    seen = np.zeros(n, dtype=bool)
    components: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        stack, members = [start], []
        while stack:
            vertex = stack.pop()
            members.append(vertex)
            for neighbour in np.flatnonzero(adjacency[vertex] & ~seen):
                seen[neighbour] = True
                stack.append(int(neighbour))
        components.append(sorted(members))
    return components


def graph_diagnostics(graph: WeightedGraph) -> dict[str, Any]:
    """Label-free structural summary for inspection, reports, and later solvers."""
    w = graph.weights
    n = len(graph.sample_ids)
    degrees = w.sum(axis=1)
    components = connected_components(w)
    isolated = [graph.sample_ids[i] for i in np.flatnonzero(degrees == 0)]
    n_edges = int(np.count_nonzero(np.triu(w, 1)))
    return {
        "n_vertices": n,
        "n_edges": n_edges,
        "edge_density": n_edges / (n * (n - 1) / 2),
        "n_components": len(components),
        "component_sizes": [len(c) for c in components],
        "isolated_sample_ids": isolated,
        "degree_min": float(degrees.min()),
        "degree_max": float(degrees.max()),
        "degree_mean": float(degrees.mean()),
    }


def build_similarity_graph(
    representation: FeatureData, config: GraphConfig | None = None, *,
    representation_metadata: dict[str, Any] | None = None,
) -> WeightedGraph:
    """Build a ``WeightedGraph`` whose vertex i is ``representation.sample_ids[i]``.

    ``representation_metadata`` optionally records how the coordinates were made
    (for example a scaler's or PCA's ``to_dict()``); it is stored, never used.
    Raises ``ValueError`` for invalid settings or coordinates and
    ``GraphConnectivityError`` when a configured ``error`` policy is triggered.
    """
    config = GraphConfig() if config is None else config
    if not isinstance(config, GraphConfig):
        raise ValueError("config must be GraphConfig")
    data = validate_representation(representation)
    n = len(data.sample_ids)
    if n < 2:
        raise ValueError("a similarity graph needs at least two samples")
    squared = pairwise_squared_distances(data.X)

    if isinstance(config.sigma, str):
        sigma, sigma_source = median_pairwise_distance(squared), config.sigma
    else:
        sigma, sigma_source = config.sigma, "fixed"

    if config.kind == "full_rbf":
        candidate = ~np.eye(n, dtype=bool)
        neighbour_counts = None
    else:
        directed, neighbour_counts = knn_mask(squared, config.n_neighbors)
        candidate = directed | directed.T if config.symmetrization == "union" else directed & directed.T

    weights = np.where(candidate, rbf_similarity(squared, sigma), 0.0)
    np.fill_diagonal(weights, 0.0)
    upper = np.triu_indices(n, 1)

    construction = {
        "builder": "quantum_clustering.graphs.build_similarity_graph",
        "builder_version": GRAPH_BUILDER_VERSION,
        "config": config.to_dict(),
        "representation": {
            "feature_names": list(data.feature_names),
            "n_samples": n,
            "n_features": len(data.feature_names),
            "metadata": None if representation_metadata is None else _json_copy(representation_metadata),
        },
        "distance": "euclidean",
        "similarity": "rbf: exp(-d^2 / (2 sigma^2))",
        "sigma": sigma,
        "sigma_source": sigma_source,
        "diagonal": "zero_no_self_loops",
        "neighbour_tie_policy": None if neighbour_counts is None else "include_all_tied_at_kth_distance",
        "labels_used": False,
        "construction_counts": {
            "n_candidate_pairs": int(np.count_nonzero(candidate[upper])),
            "n_underflow_pairs": int(np.count_nonzero(candidate[upper] & (weights[upper] == 0))),
            "n_duplicate_pairs": int(np.count_nonzero(squared[upper] == 0)),
            "neighbour_list_sizes": None if neighbour_counts is None else {
                "min": int(neighbour_counts.min()), "max": int(neighbour_counts.max()),
                "n_vertices_extended_by_ties": int(np.count_nonzero(neighbour_counts > config.n_neighbors)),
            },
        },
    }
    graph = WeightedGraph(data.sample_ids, weights, construction)
    diagnostics = graph_diagnostics(graph)
    if config.on_isolated == "error" and diagnostics["isolated_sample_ids"]:
        raise GraphConnectivityError(
            f"isolated vertices: {diagnostics['isolated_sample_ids']}", diagnostics)
    if config.on_disconnected == "error" and diagnostics["n_components"] > 1:
        raise GraphConnectivityError(
            f"graph has {diagnostics['n_components']} components {diagnostics['component_sizes']}", diagnostics)
    return WeightedGraph(graph.sample_ids, graph.weights, {**construction, "diagnostics": diagnostics})


def make_graph_builder(
    config: GraphConfig, *, representation_metadata: dict[str, Any] | None = None,
) -> GraphBuilder:
    """Adapter satisfying the shared ``GraphBuilder(representation)`` protocol."""
    if not isinstance(config, GraphConfig):
        raise ValueError("config must be GraphConfig")

    def build(representation: FeatureData) -> WeightedGraph:
        return build_similarity_graph(representation, config,
                                      representation_metadata=representation_metadata)

    return build
