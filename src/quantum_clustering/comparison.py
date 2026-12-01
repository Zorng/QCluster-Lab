"""End-to-end comparison of K-Means, spectral clustering and QAOA on shared subsets (Issue #40).

Every method runs through its existing ``run_*_experiment`` wrapper on the **same** label-free
subset, with the same representation settings and the same shared evaluation space, so each
attempt is saved as an ordinary v1 run record. Nothing here clusters, scores or records on its
own: it only lines the existing pieces up and tabulates their records.

Diagnoses are passed only as ``evaluation_labels``; the wrappers give them to the metric step
after clustering. Subsets are chosen by ``select_subset`` without labels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .data import EvaluationLabels, FeatureData, select_subset
from .evaluation import prepare_evaluation_space
from .graphs import GraphConfig
from .interfaces import OptimizationBudget, RunRecord, WeightedGraph
from .kmeans import KMeansConfig, run_kmeans_experiment
from .objective import EXACT_MAX_VERTICES, exact_solve, is_valid_partition
from .optimizers import OptimizerConfig
from .qaoa import QAOAConfig, run_qaoa_experiment
from .spectral import SpectralConfig, run_spectral_experiment

COMPARISON_VERSION = 1
METHODS = ("kmeans", "spectral", "qaoa")


@dataclass(frozen=True)
class ComparisonSettings:
    """Validated settings, built once from the JSON configuration before anything runs."""

    name: str
    dataset: dict[str, Any]
    n_samples: int
    subset_seeds: tuple[int, ...]
    scaling: str | None
    pca_components: int | None
    evaluation_method: str
    methods: tuple[str, ...]
    graph: GraphConfig
    kmeans: KMeansConfig
    spectral: SpectralConfig
    qaoa: QAOAConfig
    optimizer: OptimizerConfig
    budget: OptimizationBudget
    initial_parameters: tuple[float, ...]


def settings_from_config(config: Mapping[str, Any]) -> ComparisonSettings:
    """Check the whole configuration up front, so no run starts with a bad setting."""
    if config.get("config_version") != 1:
        raise ValueError("config_version must be 1")
    subsets, rep, evaluation, q = (config["subsets"], config["representation"], config["evaluation"],
                                   config["qaoa"])
    methods = tuple(config["methods"])
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError(f"methods must be distinct names from {METHODS}")
    n = subsets["n_samples"]
    if type(n) is not int or n < 2:
        raise ValueError("subsets.n_samples must be an integer >= 2")
    if "qaoa" in methods and n > EXACT_MAX_VERTICES:
        raise ValueError(f"QAOA uses one qubit per sample: n_samples must be <= {EXACT_MAX_VERTICES}")
    seeds = tuple(subsets["seeds"])
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("subsets.seeds must be distinct nonnegative integers")
    if evaluation.get("fit_population") != "full_unlabeled_dataset":
        raise ValueError("only evaluation.fit_population = full_unlabeled_dataset is implemented")
    kmeans = KMeansConfig(**config["kmeans"])
    qaoa = QAOAConfig(p=q["p"], penalty=q["penalty"], optimization_shots=q["optimization_shots"],
                      final_shots=q["final_shots"], seed=q["seed"])
    initial = tuple(float(v) for v in q["initial_parameters"])
    if len(initial) != 2 * qaoa.p:
        raise ValueError("qaoa.initial_parameters needs one gamma and one beta per layer")
    dataset = dict(config["dataset"])
    if not isinstance(dataset.get("id"), str) or not dataset["id"]:
        raise ValueError("dataset.id is required")
    return ComparisonSettings(
        name=str(config["name"]), dataset=dataset, n_samples=n, subset_seeds=seeds,
        scaling=rep["scaling"], pca_components=rep["pca_components"], evaluation_method=evaluation["method"],
        methods=methods, graph=GraphConfig(**config["graph"]), kmeans=kmeans,
        spectral=SpectralConfig(n_clusters=kmeans.n_clusters, kmeans=kmeans), qaoa=qaoa,
        optimizer=OptimizerConfig(**q["optimizer"]), budget=OptimizationBudget(**q["budget"]),
        initial_parameters=initial)


def load_comparison_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_comparison(features: FeatureData, labels: EvaluationLabels | None, settings: ComparisonSettings, *,
                   source_sha256: str | None, project_root: str | Path = ".",
                   output_dir: str | Path | None = None, kind: str = "experiment") -> list[RunRecord]:
    """Run every configured method on every subset; return all records, invalid and failed included.

    ``features`` is the full unlabeled table. The evaluation scaler is fitted on it once, then
    each subset is scored in that shared space. ``labels`` (optional) are used only for ARI.
    """
    expected = settings.dataset.get("sha256")
    if expected is not None and source_sha256 != expected:
        raise ValueError("dataset checksum differs from the configured one; record it as a different dataset")
    records: list[RunRecord] = []
    for seed in settings.subset_seeds:
        subset = select_subset(features, settings.n_samples, seed)
        space = prepare_evaluation_space(features, method=settings.evaluation_method, evaluation_features=subset)
        dataset = {**{k: v for k, v in settings.dataset.items() if k != "path"}, "sha256": source_sha256,
                   "selection": {"method": "select_subset", "n_samples": settings.n_samples, "seed": seed,
                                 "labels_used": False},
                   "comparison": {"name": settings.name, "version": COMPARISON_VERSION}}
        common = dict(dataset=dataset, scaling=settings.scaling, pca_components=settings.pca_components,
                      representation_metadata={"comparison": settings.name, "subset_seed": seed},
                      evaluation_space=space, evaluation_labels=labels, project_root=project_root,
                      output_dir=output_dir, kind=kind)
        for method in settings.methods:
            if method == "kmeans":
                record = run_kmeans_experiment(subset, config=settings.kmeans, **common)
            elif method == "spectral":
                record = run_spectral_experiment(subset, graph_config=settings.graph, config=settings.spectral,
                                                 **common)
            else:
                record = run_qaoa_experiment(subset, config=settings.qaoa, graph_config=settings.graph,
                                             optimizer=settings.optimizer, budget=settings.budget,
                                             initial_parameters=np.array(settings.initial_parameters), **common)
            records.append(record)
    return records


def _method(record: Mapping[str, Any]) -> str:
    return {"direct_kmeans": "kmeans", "spectral_clustering_njw": "spectral",
            "qaoa_similarity_cut": "qaoa"}.get(record["configuration"].get("method"),
                                               record["configuration"].get("method", "unknown"))


def qaoa_objective_gap(record: Mapping[str, Any]) -> dict[str, Any]:
    """Selected QAOA cost vs the exact best two-group cost of the same graph and penalty.

    Uses the graph saved in the record. Not a quality metric: it checks how close the quantum
    search came to the optimum of its own objective.
    """
    graph = record["outputs"].get("graph")
    solver = record["outputs"].get("solver") or {}
    if graph is None or solver.get("labels") is None:
        return {"exact_best_cost": None, "gap": None, "reason": "no_graph_or_partition"}
    penalty = record["configuration"]["qaoa"]["penalty"]
    weighted = WeightedGraph(tuple(graph["sample_ids"]), np.array(graph["weights"]))
    exact = exact_solve(weighted, penalty)
    labels = np.array(solver["labels"])
    if not is_valid_partition(labels):
        return {"exact_best_cost": exact.best_valid_cost, "gap": None, "reason": "single_group_selected"}
    gap = exact.gap_to_best_valid(labels, solver["objective_value"])
    bits = "".join(map(str, solver["labels"]))
    return {"exact_best_cost": exact.best_valid_cost, "gap": gap,
            "reached_optimum": bits in exact.best_valid_minimizers, "reason": None}


def comparison_rows(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One flat row per attempt, for tables and plots. Nulls stay null, with their reasons."""
    rows = []
    for record in records:
        partition = record["outputs"].get("partition") or {}
        selection = record["dataset"].get("selection", {})
        total = record["resources"]["total"]
        row = {
            "method": _method(record), "subset_seed": selection.get("seed"), "run_id": record["run_id"],
            "status": record["status"], "valid": record["validity"]["valid"],
            "reason": record["validity"]["reason"] or record["failure_reason"],
            "cluster_sizes": partition.get("cluster_sizes"),
            "silhouette": record["metrics"]["silhouette"]["value"],
            "silhouette_reason": record["metrics"]["silhouette"]["reason"],
            "ari": record["metrics"]["ari"]["value"], "ari_reason": record["metrics"]["ari"]["reason"],
            "end_to_end_seconds": record["timing"]["end_to_end_seconds"],
            "objective_evaluations": total["objective_evaluations"],
            "circuit_executions": total["circuit_executions"], "shots": total["shots"],
            "assignment_cost": (record["outputs"].get("solver") or {}).get("objective_value"),
            "qaoa_exact_best_cost": None, "qaoa_gap": None, "qaoa_reached_optimum": None,
        }
        if row["method"] == "qaoa":
            gap = qaoa_objective_gap(record)
            row.update(qaoa_exact_best_cost=gap["exact_best_cost"], qaoa_gap=gap["gap"],
                       qaoa_reached_optimum=gap.get("reached_optimum"))
        rows.append(row)
    return rows


def method_summary(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per-method counts and medians over the subsets where a value exists.

    Every method saw the same subsets, so a median per method compares matched conditions.
    ``n`` columns show how many runs each median uses; unavailable values are not counted as 0.
    """
    by_method: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)

    def median(values: list[float]) -> float | None:
        return float(np.median(values)) if values else None

    summary = []
    for method, group in by_method.items():
        sil = [r["silhouette"] for r in group if r["silhouette"] is not None]
        ari = [r["ari"] for r in group if r["ari"] is not None]
        secs = [r["end_to_end_seconds"] for r in group if r["end_to_end_seconds"] is not None]
        summary.append({
            "method": method, "attempts": len(group),
            "valid": sum(bool(r["valid"]) for r in group),
            "invalid": sum(r["status"] == "completed" and not r["valid"] for r in group),
            "failed": sum(r["status"] == "failed" for r in group),
            "silhouette_median": median(sil), "silhouette_n": len(sil),
            "ari_median": median(ari), "ari_n": len(ari),
            "seconds_median": median(secs),
            "circuit_executions_total": (None if any(r["circuit_executions"] is None for r in group)
                                         else sum(r["circuit_executions"] for r in group)),
            "shots_total": None if any(r["shots"] is None for r in group) else sum(r["shots"] for r in group),
        })
    return summary
