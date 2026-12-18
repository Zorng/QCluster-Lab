"""Fit full-feature PCA once per representation and compare matched clustering runs."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .data import FEATURE_NAMES, FeatureData, load_wdbc, select_features, select_subset
from .evaluation import EvaluationSpace
from .full_pca_experiment import (feature_panel_details, fit_full_classical_pca, fit_full_quantum_pca,
                                  prepare_full_pca, validate_paired_components)
from .graphs import GraphConfig, median_pairwise_distance, pairwise_squared_distances
from .interfaces import OptimizationBudget, WeightedGraph, validate_representation
from .kmeans import KMeansConfig
from .objective import EXACT_MAX_VERTICES, cut_weight
from .optimizers import OptimizerConfig
from .pca_clustering import METHODS, _outcome, _pair, check_projection_rotation, run_projection_clustering
from .qaoa import QAOAConfig
from .run_records import code_provenance, feature_identity, software_versions

CONFIG = "configs/full_feature_pca_clustering.json"
MEASURES = ("silhouette_delta", "ari_delta", "solver_seconds_delta")
ROTATION_FIELDS = ("representation_id", "components", "subset_seed", "passed", "reason",
                   "distance_sq_max_abs", "graph_weight_max_abs", "tolerance")


def _json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _csv(path, rows, *, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def _validate_plan(protocol):
    dataset = protocol["dataset"]
    graph = protocol["graph"]
    if (protocol["config_version"] != 1 or protocol["scaling"] != "zscore"
            or (protocol.get("feature_names") is None and protocol["components"] != [2, 4])
            or dataset["fit_shape"] != [569, 30]
            or graph != {"kind": "full_rbf", "sigma_policy": "shared_scaled_original_subset_median"}):
        raise ValueError("configuration must declare the matched WDBC protocol")
    repeats = protocol["solver_repeats"]
    for seeds in (dataset["subset_seeds"], protocol["quantum_pca"]["seeds"],
                  [row["solver_seed"] for row in repeats], [row["qaoa_sampling_root_seed"] for row in repeats]):
        if len(seeds) < 2 or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("each seed list needs at least two distinct nonnegative integers")
    if type(dataset["subset_size"]) is not int or not 3 <= dataset["subset_size"] <= EXACT_MAX_VERTICES:
        raise ValueError("the subset size must support Silhouette and exact-simulator QAOA")


def _fit_representation(scaled, k, quantum_settings, seed):
    started = perf_counter()
    result = {"representation_id": f"pca-{uuid4().hex}", "branch": "classical" if seed is None else "quantum",
              "components": k, "quantum_seed": seed, "status": "failed", "reason": None,
              "fit": None, "identity": None, "scores": None, "rotation_checks": [], "downstream_run_ids": [],
              "resources": {key: 0 if seed is None else None for key in
                            ("discovery_shots", "tomography_shots", "tomography_settings", "tomography_accepted_shots")},
              "timing": {}}
    projection = None
    try:
        if seed is None:
            fitted, candidate, fit_seconds, transform_seconds = fit_full_classical_pca(scaled, k)
            result.update(fit=fitted.to_dict(), timing={"fit_seconds": fit_seconds, "transform_seconds": transform_seconds})
        else:
            measured = fit_full_quantum_pca(scaled, k, quantum_settings, seed)
            metadata = {key: value for key, value in measured.items() if key != "scores"}
            diagnostics = measured["diagnostics"]
            result.update(fit=metadata, timing=diagnostics["timing_seconds"], resources={**measured["resources"],
                          "tomography_accepted_shots": sum(diagnostics.get("accepted_per_basis", {}).values())})
            if measured["status"] != "completed":
                reason = measured["reason"]
                if reason.startswith(("unresolved", "merged or degenerate", "insufficient resolved")):
                    result["status"] = "unresolved"
                raise ValueError(reason)
            if tuple(measured["feature_names"]) != scaled.feature_names:
                raise ValueError("quantum PCA fit changed the original feature order")
            candidate = FeatureData(tuple(measured["sample_ids"]), tuple(f"QPC{i+1}" for i in range(k)),
                                    np.asarray(measured["scores"], dtype=float))
        checked = validate_representation(candidate, expected_ids=scaled.sample_ids)
        if checked.X.shape != (len(scaled.sample_ids), k):
            raise ValueError("PCA scores do not match the full-data sample population and retained dimension")
        result.update(status="completed", identity=feature_identity(checked), scores=checked.X.tolist())
        projection = checked
    except (ValueError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    result["timing"] = {**result["timing"], "charged_fit_seconds": perf_counter() - started}
    return result, projection


def fit_full_representation(scaled: FeatureData, k: int, quantum_settings: dict | None = None,
                            seed: int | None = None) -> tuple[dict, FeatureData | None]:
    """Fit one PCA representation on the full scaled population, as the #61 study does (#71).

    ``seed=None`` fits classical PCA; an integer seed fits the measured (quantum-assisted) subspace
    with ``quantum_settings`` (``phase_bits``, ``discovery_shots``, ``tomography_shots_per_basis``).
    Returns ``(fit_record, projection)``: the record holds status, reason, fit metadata, feature
    identity, scores, resources (shots including rejected ones) and timing; ``projection`` is the
    full-population scores as ``FeatureData`` (QPC1..k), or ``None`` when the fit failed or was
    unresolved. Never falls back to classical PCA.
    """
    return _fit_representation(scaled, k, quantum_settings, seed)


def _run_row(method, record, fit, context, attempt_id):
    output = {} if record is None else record["outputs"]
    solver = output.get("solver") or {}
    partition = output.get("partition") or {}
    valid = _outcome(record) == "valid"
    graph_cost = None
    if valid and "graph" in output:
        graph = output["graph"]
        weighted = WeightedGraph(tuple(graph["sample_ids"]), np.asarray(graph["weights"]))
        graph_cost = float(cut_weight(weighted, np.asarray(solver["labels"])))
    metrics = {} if record is None else record["metrics"]
    timing = {} if record is None else record["timing"]
    resources = {} if record is None else record["resources"]["total"]
    run_id = None if record is None else record["run_id"]
    reason = fit["reason"] if record is None else record["failure_reason"] or partition.get("reason")
    return {**context, "attempt_id": attempt_id, "method": method, "branch": fit["branch"],
            "representation_id": fit["representation_id"], "representation_measurement_seed": fit["quantum_seed"],
            "status": "skipped" if record is None else _outcome(record), "reason": reason, "run_id": run_id,
            "record_path": None if run_id is None else f"runs/{run_id}/record.json",
            "cluster_sizes": partition.get("cluster_sizes"), "assignment_cost": solver.get("objective_value"),
            "graph_cut_weight": graph_cost, "solver_seconds": timing.get("measured_pipeline_seconds"),
            "metrics_seconds": timing.get("metrics_seconds"), "circuit_executions": resources.get("circuit_executions"),
            "objective_evaluations": resources.get("objective_evaluations"), "shots": resources.get("shots"),
            **{key: metrics.get(key, {}).get("value") for key in ("silhouette", "ari")},
            **{f"{key}_reason": metrics.get(key, {}).get("reason", reason) for key in ("silhouette", "ari")}}


def _summarize(pairs):
    summary = []
    for k in sorted({row["components"] for row in pairs}):
        for method in METHODS:
            matched = [row for row in pairs if row["components"] == k and row["method"] == method]
            counts = {f"{branch}_{status}_pairs": sum(row[f"{branch}_outcome"] == status for row in matched)
                      for branch in ("classical", "quantum") for status in ("valid", "invalid", "failed", "not_attempted")}
            row = {"components": k, "method": method, "planned_pairs": len(matched), **counts}
            for metric in (*MEASURES, "partition_ari"):
                comparable = [pair for pair in matched if pair[metric] is not None]
                values = [pair[metric] for pair in comparable]
                row.update({f"{metric}_n": len(values), f"{metric}_median": float(np.median(values)) if values else None,
                            f"{metric}_min": min(values) if values else None, f"{metric}_max": max(values) if values else None})
                if metric != "partition_ari":
                    measure = metric.removesuffix("_delta")
                    for branch in ("classical", "quantum"):
                        key = f"{branch}_{measure}"
                        row[f"{key}_median"] = float(np.median([pair[key] for pair in comparable])) if comparable else None
            summary.append(row)
    return summary


def _plot_pairs(pairs, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    components = sorted({pair["components"] for pair in pairs})
    fig, axes = plt.subplots(2, len(components), figsize=(4.5 * len(components), 6), squeeze=False,
                             sharex=True, sharey="row", layout="constrained")
    labels = ["K-Means", "Spectral", "QAOA"]
    for column, k in enumerate(components):
        for row, (metric, name) in enumerate((("silhouette_delta", "Silhouette"), ("ari_delta", "ARI"))):
            axis = axes[row, column]
            axis.axhline(0, color="#766e67", linewidth=1, linestyle="--")
            for position, method in enumerate(METHODS):
                subset = [pair for pair in pairs if pair["components"] == k and pair["method"] == method]
                values = [pair[metric] for pair in subset if pair[metric] is not None]
                axis.text(position, 0.95, f"{len(values)}/{len(subset)}", transform=axis.get_xaxis_transform(),
                          ha="center", va="top", fontsize=8, color="#484d53")
                if values:
                    offsets = np.linspace(-0.16, 0.16, len(values)) if len(values) > 1 else [0.]
                    axis.scatter(position + np.asarray(offsets), values, color="#1b7280", alpha=0.65, s=22)
                    axis.scatter(position, np.median(values), marker="D", color="#a54724", s=38, zorder=3)
            axis.set_xticks(range(len(METHODS)), labels)
            axis.set_xlim(-0.5, 2.5)
            axis.margins(y=0.22)
            if row == 0:
                axis.set_title(f"{k} retained dimensions")
            if column == 0:
                axis.set_ylabel(f"{name} difference")
    fig.suptitle("WDBC clustering after PCA · quantum-assisted minus classical")
    fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", color="#1b7280", label="Paired run"),
                        Line2D([], [], linestyle="none", marker="D", color="#a54724", label="Median")],
               loc="outside lower center", ncols=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _cluster_fit(fit, projection, *, dataset, subjects, labels, scaler, options, config, root, output, provenance):
    attempts, runs = [], {}
    k = fit["components"]
    rotation, _ = np.linalg.qr(np.random.default_rng(config["rotation_seed"]).standard_normal((k, k)))
    qaoa_settings = config["qaoa"]
    for seed, (evaluation, indices, graph) in subjects.items():
        sample_ids = evaluation.features.sample_ids
        projected = None if projection is None else FeatureData(sample_ids, projection.feature_names, projection.X[indices])
        if projected is not None:
            try:
                check = check_projection_rotation(projected, rotation, graph)
            except ValueError as exc:
                check = {"passed": False, "reason": str(exc)}
            fit["rotation_checks"].append({"subset_seed": seed, **check})
        for repeat, solver_settings in zip(config["solver_repeats"], options, strict=True):
            context = {"study_id": provenance["study_id"], "components": k, "subset_seed": seed,
                       "sample_ids": list(sample_ids), **repeat}
            records = {}
            if projected is not None:
                common = {"dataset": {**dataset, "selection": {"seed": seed, "n_samples": len(sample_ids),
                                                               "labels_used": False}},
                          "evaluation_space": evaluation, "evaluation_labels": labels, "project_root": root,
                          "output_dir": output / "runs", "scaling": None, "pca_components": None,
                          "representation_metadata": {**context, "pca_source_id": fit["representation_id"],
                                                      "pca_branch": fit["branch"], "quantum_pca_seed": fit["quantum_seed"],
                                                      "fit_input_sha256": provenance["scaled_input_sha256"],
                                                      "configuration_sha256": provenance["configuration_sha256"],
                                                      "bandwidth_policy": config["graph"]["sigma_policy"],
                                                      "representation_reused": True, "fit_cost_accounted_in": "study.json"}}
                records = run_projection_clustering(projected, **solver_settings, graph_config=graph, options=common,
                                                     initial_parameters=qaoa_settings["initial_parameters"])
            for method in METHODS:
                record = records.get(method)
                key = (seed, repeat["solver_seed"], method)
                attempt = _run_row(method, record, fit, context, f"attempt-{uuid4().hex}")
                attempts.append(attempt)
                runs[key] = (attempt, record)
                if record is not None:
                    fit["downstream_run_ids"].append(record["run_id"])
    return attempts, runs


def _pair_fits(classical_fit, classical_runs, fit, runs):
    for key, (right, quantum) in runs.items():
        left, classical = classical_runs[key]
        row = _pair(right["method"], classical, quantum, fit, classical_reason=classical_fit["reason"])
        left_seconds, right_seconds = left["solver_seconds"], right["solver_seconds"]
        comparable = left["status"] == right["status"] == "valid"
        yield {**row, **{name: right[name] for name in ("study_id", "components", "subset_seed", "solver_seed",
                                                       "qaoa_sampling_root_seed", "sample_ids")},
               "classical_pca_id": classical_fit["representation_id"],
               "classical_attempt_id": left["attempt_id"], "quantum_attempt_id": right["attempt_id"],
               "classical_solver_seconds": left_seconds, "quantum_solver_seconds": right_seconds,
               "solver_seconds_delta": right_seconds - left_seconds if comparable else None}


def run_full_pca_clustering_study(project_root: str | Path, *, feature_names: list[str] | tuple[str, ...] | None = None,
                                 config: dict | None = None) -> tuple[Path, dict]:
    """Run the configured WDBC study and save a portable manifest and report exports."""
    root = Path(project_root).resolve()
    config_bytes = (root / CONFIG).read_bytes() if config is None else None
    config = json.loads(config_bytes) if config_bytes is not None else dict(config)
    if feature_names is not None:
        config["feature_names"] = feature_names
    feature_names = config.get("feature_names")
    _validate_plan(config)
    dataset = config["dataset"]
    raw = root / dataset["path"]
    if sha256(raw.read_bytes()).hexdigest() != dataset["sha256"]:
        raise ValueError("WDBC checksum differs from the configured data")
    data, labels = load_wdbc(raw)
    if list(data.X.shape) != dataset["fit_shape"] or data.feature_names != FEATURE_NAMES:
        raise ValueError("expected all 569 rows in the original 30-feature schema")
    evaluation_scaled, evaluation_scaler, scaling_seconds = prepare_full_pca(data, config["scaling"])
    evaluation_scaled = validate_representation(evaluation_scaled, expected_ids=data.sample_ids)
    if evaluation_scaled.X.shape != data.X.shape or evaluation_scaled.feature_names != data.feature_names:
        raise ValueError("shared scaling changed the configured 30-feature population")
    selected = select_features(data, feature_names)
    scaled, scaler = evaluation_scaled, evaluation_scaler
    if selected is not data:
        scaled, scaler, fit_scaling_seconds = prepare_full_pca(selected, config["scaling"])
        scaling_seconds += fit_scaling_seconds
    validate_paired_components(scaled, config["components"])
    if feature_names is not None:
        config["feature_names"] = list(selected.feature_names)
    if config_bytes is None or feature_names is not None:
        config_bytes = (json.dumps(config, indent=2, allow_nan=False) + "\n").encode("utf-8")

    start = perf_counter()
    subjects = {}
    positions = {sample_id: i for i, sample_id in enumerate(scaled.sample_ids)}
    for seed in dataset["subset_seeds"]:
        subset = select_subset(evaluation_scaled, dataset["subset_size"], seed)
        sigma = median_pairwise_distance(pairwise_squared_distances(subset.X))
        graph = GraphConfig(kind=config["graph"]["kind"], sigma=sigma)
        subjects[seed] = (EvaluationSpace(subset, evaluation_scaler), [positions[key] for key in subset.sample_ids], graph)
    subset_seconds = perf_counter() - start

    qaoa = config["qaoa"]
    solver_options = [{"kmeans": KMeansConfig(**config["kmeans"], random_state=repeat["solver_seed"]),
                       "qaoa": QAOAConfig(**qaoa["circuit"], seed=repeat["qaoa_sampling_root_seed"]),
                       "optimizer": OptimizerConfig(**qaoa["optimizer"], seed=repeat["solver_seed"]),
                       "budget": OptimizationBudget(**qaoa["budget"])} for repeat in config["solver_repeats"]]
    study_id = f"study-{uuid4().hex}"
    code = code_provenance(root)
    versions = software_versions()
    folder = "selected_feature_pca_clustering" if feature_names is not None else "full_feature_pca_clustering"
    output = root / "results" / folder / study_id
    (output / "fits").mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_bytes(config_bytes)
    evaluation_identity = feature_identity(evaluation_scaled)
    scaled_identity = evaluation_identity if scaled is evaluation_scaled else feature_identity(scaled)
    provenance = {"study_id": study_id, "configuration_sha256": sha256(config_bytes).hexdigest(),
                  "scaled_input_sha256": scaled_identity["input_sha256"]}
    if feature_names is not None:
        provenance.update(feature_panel=feature_panel_details(scaler, config["quantum_pca"]), fit_input=scaled_identity,
                          evaluation_input_sha256=evaluation_identity["input_sha256"])
    context = {"dataset": {"id": dataset["id"], "sha256": dataset["sha256"]}, "subjects": subjects, "labels": labels,
              "scaler": evaluation_scaler, "options": solver_options, "config": config, "root": root, "output": output,
               "provenance": provenance}

    fits, attempts, pairs = [], [], []
    for k in config["components"]:
        for seed in (None, *config["quantum_pca"]["seeds"]):
            fit, projection = _fit_representation(scaled, k, config["quantum_pca"], seed)
            fit.update(provenance)
            rows, runs = _cluster_fit(fit, projection, **context)
            path = f"fits/{fit['representation_id']}.json"
            _json(output / path, fit)
            resources = fit["resources"]
            measured, accepted = resources.get("tomography_shots"), resources.get("tomography_accepted_shots")
            fits.append({"representation_id": fit["representation_id"], "branch": fit["branch"], "components": k,
                         "representation_measurement_seed": seed, "status": fit["status"], "reason": fit["reason"],
                         "record_path": path, "solver_runs": len(fit["downstream_run_ids"]),
                         **{key: resources.get(key) for key in ("discovery_shots", "tomography_shots", "tomography_settings",
                                                               "tomography_accepted_shots", "target_basis_states")},
                         "tomography_rejected_shots": None if measured is None or accepted is None else measured - accepted,
                         "charged_fit_seconds": fit["timing"]["charged_fit_seconds"], "rotation_checks": fit["rotation_checks"]})
            attempts.extend(rows)
            if seed is None:
                classical_fit, classical_runs = fit, runs
            else:
                pairs.extend(_pair_fits(classical_fit, classical_runs, fit, runs))

    manifest = _export_study(output, provenance, config, dataset, data, evaluation_identity, evaluation_scaler, subjects,
                             scaling_seconds, subset_seconds, fits, attempts, pairs, code, versions,
                             fit_scaler=scaler if feature_names is not None else None)
    return output, manifest


def _export_study(output, provenance, config, dataset, data, scaled_identity, scaler, subjects,
                  scaling_seconds, subset_seconds, fits, attempts, pairs, code, versions, *, fit_scaler=None):
    fit_rows = [{key: value for key, value in fit.items() if key != "rotation_checks"} for fit in fits]
    rotations = [{"representation_id": fit["representation_id"], "components": fit["components"], **row}
                 for fit in fits for row in fit["rotation_checks"]]
    tables = {name: f"{name}.csv" for name in ("attempts", "pairs", "paired_summary", "fit_resources", "rotation_checks")}
    for name, rows in zip(tables, (attempts, pairs, _summarize(pairs), fit_rows, rotations), strict=True):
        _csv(output / tables[name], rows, fields=ROTATION_FIELDS if name == "rotation_checks" else None)
    _plot_pairs(pairs, output / "paired_quality.png")
    kind = "selected_feature_pca_clustering" if "feature_panel" in provenance else "full_feature_pca_clustering"
    manifest = {**provenance, "schema_version": 1, "kind": kind, "status": "completed",
                "config_path": "config.json", "code": code, "versions": versions,
                "dataset": {"id": dataset["id"], "sha256": dataset["sha256"], "raw": feature_identity(data),
                            "scaled": scaled_identity}, "scaler": scaler.to_dict(), "seeds": {
                    "representation_measurement": config["quantum_pca"]["seeds"], "subset": dataset["subset_seeds"],
                    "downstream_repeats": config["solver_repeats"], "rotation": config["rotation_seed"]},
                "subsets": [{"seed": seed, "sample_ids": list(space.features.sample_ids), "graph": graph.to_dict()}
                            for seed, (space, _, graph) in subjects.items()],
                "fit_records": fit_rows, "attempt_counts": {status: sum(row["status"] == status for row in attempts)
                                                              for status in ("valid", "invalid", "failed", "skipped")},
                "run_records": [{"run_id": row["run_id"], "path": row["record_path"]} for row in attempts if row["run_id"]],
                "rotation_checks_passed": bool(rotations) and all(row["passed"] for row in rotations),
                "accounting": {"shared_scaling_seconds": scaling_seconds, "shared_subset_and_bandwidth_seconds": subset_seconds,
                               "pca_fit_seconds": sum(row["charged_fit_seconds"] for row in fits),
                               "pca_shots_recorded": sum((row["discovery_shots"] or 0) + (row["tomography_shots"] or 0) for row in fits),
                               "pca_shot_counts_complete": all(row["discovery_shots"] is not None for row in fits),
                               "downstream_solver_seconds": sum(row["solver_seconds"] or 0 for row in attempts),
                               "downstream_metrics_seconds": sum(row["metrics_seconds"] or 0 for row in attempts),
                               "downstream_shots": sum(row["shots"] or 0 for row in attempts)},
                "tables": tables, "figures": {"paired_quality": "paired_quality.png"}}
    if fit_scaler is not None:
        manifest["fit_scaler"] = fit_scaler.to_dict()
    _json(output / "study.json", manifest)
    return manifest
