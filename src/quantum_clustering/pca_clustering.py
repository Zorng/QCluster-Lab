"""Compare downstream clustering after matched classical and quantum PCA fits."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .data import EvaluationLabels, FeatureData
from .evaluation import EvaluationSpace
from .graphs import GraphConfig, build_similarity_graph, median_pairwise_distance, pairwise_squared_distances
from .interfaces import OptimizationBudget, validate_representation
from .kmeans import KMeansConfig, run_kmeans_experiment
from .optimizers import OptimizerConfig
from .pca_comparison import _compare_pca
from .qaoa import QAOAConfig, run_qaoa_experiment
from .run_records import feature_identity
from .spectral import SpectralConfig, run_spectral_experiment

METHODS = ("kmeans", "spectral", "qaoa")
SIGN_TOLERANCE = 1e-12


def _projection(scores: dict, sample_ids: tuple[str, ...]) -> FeatureData:
    projected = FeatureData(tuple(scores["sample_ids"]), tuple(scores["feature_names"]),
                            np.asarray(scores["values"], dtype=float).reshape(-1, 1))
    return validate_representation(projected, expected_ids=sample_ids)


def _sign_check(projection: FeatureData, config: GraphConfig) -> dict:
    return _geometry_check(projection, -projection.X, config, SIGN_TOLERANCE)


def _geometry_check(projection: FeatureData, transformed: np.ndarray, config: GraphConfig, tolerance: float) -> dict:
    rotated = FeatureData(projection.sample_ids, projection.feature_names, transformed)
    distance_error = np.abs(pairwise_squared_distances(projection.X) - pairwise_squared_distances(rotated.X)).max()
    weight_error = np.abs(build_similarity_graph(projection, config).weights
                          - build_similarity_graph(rotated, config).weights).max()
    return {"distance_sq_max_abs": float(distance_error), "graph_weight_max_abs": float(weight_error),
            "tolerance": tolerance, "passed": bool(max(distance_error, weight_error) <= tolerance)}


def check_projection_rotation(projection: FeatureData, rotation: np.ndarray, config: GraphConfig) -> dict:
    """Check the geometry that downstream solvers consume after a basis rotation."""
    k = projection.X.shape[1]
    if rotation.shape != (k, k) or not np.allclose(rotation.T @ rotation, np.eye(k), rtol=0, atol=1e-12):
        raise ValueError("the basis change must be orthonormal and match the retained dimension")
    return _geometry_check(projection, projection.X @ rotation, config, 1e-10)


def _outcome(record: dict | None) -> str:
    if record is None:
        return "not_attempted"
    if record["status"] == "failed":
        return "failed"
    return "valid" if record["outputs"]["partition"]["valid"] else "invalid"


def _pair(method: str, classical: dict | None, quantum: dict | None, attempt: dict, *, classical_reason=None) -> dict:
    left = {} if classical is None else classical["outputs"]
    right = {} if quantum is None else quantum["outputs"]
    statuses = (_outcome(classical), _outcome(quantum))
    paired_valid = statuses == ("valid", "valid")
    agreement = None
    graph_mae = graph_max = None
    if paired_valid:
        agreement = float(adjusted_rand_score(left["solver"]["labels"], right["solver"]["labels"]))
    if left.get("graph") is not None and right.get("graph") is not None:
        if left["graph"]["sample_ids"] != right["graph"]["sample_ids"]:
            raise ValueError("PCA graph row order differs")
        weights = np.abs(np.asarray(left["graph"]["weights"]) - np.asarray(right["graph"]["weights"]))
        differences = weights[np.triu_indices(weights.shape[0], 1)]
        graph_mae, graph_max = float(differences.mean()), float(differences.max())

    def metric(record: dict | None, name: str, reason: str | None) -> dict:
        return {"value": None, "reason": reason} if record is None else record["metrics"][name]

    row = {
        "method": method, "quantum_seed": attempt["quantum_seed"],
        "quantum_pca_id": attempt["representation_id"], "quantum_pca_status": attempt["status"],
        "quantum_pca_reason": attempt["reason"],
        "classical_run_id": None if classical is None else classical["run_id"],
        "quantum_run_id": None if quantum is None else quantum["run_id"],
        "classical_outcome": statuses[0], "quantum_outcome": statuses[1],
        "graph_weight_mae": graph_mae, "graph_weight_max_abs": graph_max,
        "partition_ari": agreement, "same_partition": None if agreement is None else agreement == 1.0,
    }
    for name in ("silhouette", "ari"):
        first, second = metric(classical, name, classical_reason), metric(quantum, name, attempt["reason"])
        row[f"classical_{name}"], row[f"quantum_{name}"] = first["value"], second["value"]
        row[f"classical_{name}_reason"], row[f"quantum_{name}_reason"] = first["reason"], second["reason"]
        row[f"{name}_delta"] = (
            second["value"] - first["value"] if first["value"] is not None and second["value"] is not None else None
        )
    return row


def run_projection_clustering(projected: FeatureData, *, kmeans: KMeansConfig, qaoa: QAOAConfig,
                              optimizer: OptimizerConfig, budget: OptimizationBudget, initial_parameters,
                              graph_config: GraphConfig, options: dict, graph_setup_seconds: float = 0.) -> dict:
    """Run the three established solvers on already-fitted coordinates without refitting."""
    spectral = SpectralConfig(n_clusters=kmeans.n_clusters, kmeans=kmeans)
    graph_options = {**options, "shared_setup_seconds": options.get("shared_setup_seconds", 0.) + graph_setup_seconds}
    return {
        "kmeans": run_kmeans_experiment(projected, config=kmeans, **options),
        "spectral": run_spectral_experiment(projected, config=spectral, graph_config=graph_config, **graph_options),
        "qaoa": run_qaoa_experiment(projected, config=qaoa, graph_config=graph_config, optimizer=optimizer, budget=budget,
                                   initial_parameters=initial_parameters, **graph_options),
    }


def run_pca_clustering(
    data: FeatureData, labels: EvaluationLabels | None, protocol: dict, *,
    dataset: dict, output_dir: str | Path, project_root: str | Path = ".",
    quantum_seeds: list[int] | None = None, kind: str = "experiment",
) -> dict:
    """Fit each PCA once, then record fresh clustering runs from its saved projection."""
    if protocol["retained_components"] != 1 or protocol["graph"]["sigma_policy"] != "shared_scaled_input_median":
        raise ValueError("the study needs one component and a common bandwidth from scaled inputs")
    quantum_settings = protocol["quantum_pca"]
    seeds = quantum_settings["seeds"] if quantum_seeds is None else quantum_seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError("quantum PCA measurement seeds must be unique per case")
    kmeans = KMeansConfig(**protocol["kmeans"])
    qaoa_settings = protocol["qaoa"]
    qaoa = QAOAConfig(**qaoa_settings["circuit"])
    optimizer = OptimizerConfig(**qaoa_settings["optimizer"])
    budget = OptimizationBudget(**qaoa_settings["budget"])

    fits, scaled, scaler = _compare_pca(data, scaling=protocol["scaling"], seeds=seeds, m=quantum_settings["m"],
                                        shots_per_setting=quantum_settings["shots_per_setting"])
    evaluation = EvaluationSpace(scaled, scaler)
    start = perf_counter()
    graph = GraphConfig(kind=protocol["graph"]["kind"],
                        sigma=median_pairwise_distance(pairwise_squared_distances(scaled.X)))
    bandwidth_seconds = perf_counter() - start
    source = feature_identity(data)
    common = dict(dataset=dataset, evaluation_space=evaluation, evaluation_labels=labels,
                  project_root=project_root, output_dir=output_dir, kind=kind,
                  scaling=None, pca_components=None)

    def cluster(projected: FeatureData, attempt: dict) -> dict:
        metadata = {
            "pca_source_id": attempt["representation_id"], "pca_branch": attempt["branch"],
            "quantum_pca_seed": attempt["quantum_seed"], "raw_input": source,
            "pca_fit": attempt["fit"], "scaler": fits["scaler"],
            "representation_timing": attempt["timing"], "representation_resources": attempt["resources"],
            "bandwidth_policy": protocol["graph"]["sigma_policy"],
        }
        options = dict(**common, representation_metadata=metadata, shared_setup_seconds=attempt["preprocessing_seconds"])
        runs = run_projection_clustering(projected, kmeans=kmeans, qaoa=qaoa, optimizer=optimizer, budget=budget,
                                         initial_parameters=qaoa_settings["initial_parameters"], graph_config=graph,
                                         options=options, graph_setup_seconds=bandwidth_seconds)
        attempt["downstream_run_ids"] = {method: record["run_id"] for method, record in runs.items()}
        attempt["sign_check"] = _sign_check(projected, graph)
        return runs

    classical = {
        "representation_id": f"pca-{uuid4().hex}", "branch": "classical", "quantum_seed": None,
        "status": "completed", "reason": None, "fit": fits["classical_fit"],
        "timing": fits["timing"], "preprocessing_seconds": fits["timing"]["classical_pipeline_seconds"],
        "resources": {"circuit_executions": 0, "shots": 0},
    }
    left = cluster(_projection(fits["classical_scores"], data.sample_ids), classical)
    attempts, records, pairs = [classical], list(left.values()), []
    for row, quantum in zip(fits["rows"], fits["runs"], strict=True):
        reason = quantum["reason"]
        status = quantum["status"]
        if status == "failed" and reason.startswith(("unresolved spectrum", "insufficient accepted", "tomography")):
            status = "unresolved"
        timing = {**quantum["timing"], "shared_scaling_seconds": fits["timing"]["shared_scaler_fit_transform_seconds"],
                  "projection_seconds": row["quantum_transform_seconds"]}
        preprocessing = timing["shared_scaling_seconds"] + timing["total_seconds"] + (timing["projection_seconds"] or 0.)
        attempt = {
            "representation_id": f"pca-{uuid4().hex}", "branch": "quantum", "quantum_seed": row["seed"],
            "status": status, "reason": reason, "fit": quantum["fit"], "timing": timing,
            "preprocessing_seconds": preprocessing, "resources": quantum["resources"],
            "diagnostics": quantum["diagnostics"], "axis_comparison": {
                key: value for key, value in row.items() if key not in {
                    "seed", "scores", "shots", "circuit_executions", "quantum_fit_seconds",
                    "quantum_transform_seconds", "quantum_pipeline_seconds",
                }
            },
            "downstream_run_ids": {}, "sign_check": None,
        }
        right = {} if row["scores"] is None else cluster(_projection(row["scores"], data.sample_ids), attempt)
        attempts.append(attempt)
        records.extend(right.values())
        pairs.extend(_pair(method, left[method], right.get(method), attempt) for method in METHODS)

    return {"raw_input": source, "evaluation": evaluation.to_dict(), "graph": graph.to_dict(),
            "bandwidth_seconds": bandwidth_seconds,
            "representation_attempts": attempts, "records": records, "pairs": pairs}

