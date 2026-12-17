"""Run and export the matched WDBC scaling, representation, and noise benchmark."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pennylane as qml
from threadpoolctl import threadpool_limits

from .comparison import file_sha256, load_comparison_config
from .data import FeatureData, load_wdbc, select_subset
from .evaluation import EvaluationSpace
from .full_pca_experiment import compare_subspaces, fit_full_classical_pca, fit_full_quantum_pca, prepare_full_pca
from .graphs import GraphConfig
from .interfaces import OptimizationBudget, WeightedGraph
from .kmeans import KMeansConfig, run_kmeans_experiment
from .noise import GateNoise, QAOANoise, ReadoutError
from .objective import exact_solve
from .optimizer_study import optimizer_run_seed
from .optimizers import OptimizerConfig
from .qaoa import QAOAConfig, canonical_partition, decode_counts, indices_to_counts, run_qaoa_experiment
from .run_records import code_provenance, software_versions
from .spectral import SpectralConfig, run_spectral_experiment


METHODS = ("kmeans", "spectral", "cobyla", "spsa", "adam")
METHOD_LABELS = {"kmeans": "K-Means", "spectral": "Spectral", "cobyla": "QAOA + COBYLA",
                 "spsa": "QAOA + SPSA", "adam": "QAOA + Adam"}
SCALING_LABELS = {"zscore": "Z-score", "range": "Centered range"}
REPRESENTATION_LABELS = {"no_pca": "No PCA", "pca": "Classical PCA", "qpca": "Quantum-assisted PCA"}
CONDITION_LABELS = {
    "ideal": "Ideal simulation (no noise)",
    "depolarizing": "Depolarizing gate noise",
    "readout": "Readout noise",
    "both": "Depolarizing gate + readout noise",
}
BENCHMARK_TABLE_COLUMNS = (
    "Feature scaling", "Representation", "Samples", "Subset seed", "Clustering method", "Execution condition",
    "Silhouette", "Adjusted Rand Index (ARI)", "Time to partition (ms)", "Final QAOA sampling and decoding (ms)", "Status",
)


@dataclass(frozen=True)
class Case:
    scaling: str
    representation: str
    samples: int
    subset_seed: int


def plan_cases(config, *, pilot=False):
    if config["config_version"] != 1:
        raise ValueError("unsupported extended benchmark configuration version")
    cases = [Case(*values) for values in itertools.product(
        config["scalings"], config["representations"], config["subset_sizes"], config["subset_seeds"],
    )]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("the configuration must define a nonempty grid of distinct cases")
    if pilot:
        seed = config["subset_seeds"][0]
        pilot_cases = {("range", "qpca", config["noisy_subset_size"]),
                       ("zscore", "no_pca", max(config["subset_sizes"]))}
        cases = [case for case in cases if case.subset_seed == seed
                 and (case.scaling, case.representation, case.samples) in pilot_cases]
    if not cases:
        raise ValueError("no cases match the pilot settings")
    return cases


def _prepare_representations(data, cases, config, qpca_config, *, zscore_fit=None):
    fits = {}
    for scaling in dict.fromkeys(case.scaling for case in cases):
        if scaling == "zscore" and zscore_fit is not None:
            scaled, scaler, scaling_seconds = zscore_fit
        else:
            scaled, scaler, scaling_seconds = prepare_full_pca(data, scaling)
        k = config["components"]
        pca, projected, pca_seconds, transform_seconds = fit_full_classical_pca(scaled, k)
        fits[scaling, "no_pca"] = (scaled, {"scaler": scaler.to_dict(), "seconds": scaling_seconds})
        fits[scaling, "pca"] = (projected, {"scaler": scaler.to_dict(), "pca": pca.to_dict(),
                                            "seconds": scaling_seconds + pca_seconds + transform_seconds})
        if not any(case.scaling == scaling and case.representation == "qpca" for case in cases):
            continue
        seed = config["qpca_seed"]
        start = perf_counter()
        measured = fit_full_quantum_pca(scaled, k, qpca_config, seed)
        info = {"scaler": scaler.to_dict(), "seed": seed, "status": measured["status"],
                "reason": measured.get("reason"), "seconds": scaling_seconds + perf_counter() - start,
                "diagnostics": measured.get("diagnostics")}
        features = None
        if measured["status"] == "completed":
            features = FeatureData(scaled.sample_ids, projected.feature_names, np.asarray(measured["scores"]))
            info["subspace_comparison"] = compare_subspaces(scaled, np.asarray(pca.components).T, measured["axis"])
        fits[scaling, "qpca"] = (features, info)
    return fits


def _noise_conditions(noise_config):
    gate = GateNoise(**noise_config["gate_noise"])
    readout = tuple(ReadoutError(**row) for row in noise_config["readout_noise"]["wires"])
    source = noise_config["readout_noise"]["source"]
    return {"depolarizing": QAOANoise(gate=gate), "readout": QAOANoise(readout=readout, readout_source=source),
            "both": QAOANoise(gate=gate, readout=readout, readout_source=source)}


def _conditions(case, method, config, noises):
    return ("ideal", *noises) if method in METHODS[2:] and case.samples == config["noisy_subset_size"] else ("ideal",)


def _row(case, method, condition, kmeans_seed, record=None, *, reason=None):
    outputs = {} if record is None else record["outputs"]
    qaoa = outputs.get("qaoa") or {}
    selected = (qaoa.get("final_sampling") or {}).get("selected") or {}
    timing = {} if record is None else record["timing"]
    metrics = {} if record is None else record["metrics"]
    resources = {} if record is None else record["resources"]
    configuration = {} if record is None else record["configuration"]
    partition = outputs.get("partition", {})
    status = "skipped" if record is None else record["status"]
    if record is not None and status == "completed" and not partition["valid"]:
        status = "invalid"
    return {"scaling": case.scaling, "representation": case.representation, "samples": case.samples,
            "subset_seed": case.subset_seed, "method": METHOD_LABELS[method], "condition": condition,
            "kmeans_seed": kmeans_seed if method in METHODS[:2] else None,
            "run_id": None if record is None else record["run_id"], "status": status,
            "reason": reason if record is None else record["failure_reason"] or partition.get("reason"),
            "silhouette": metrics.get("silhouette", {}).get("value"),
            "silhouette_reason": metrics.get("silhouette", {}).get("reason"), "ari": metrics.get("ari", {}).get("value"),
            "ari_reason": metrics.get("ari", {}).get("reason"), "end_to_end_seconds": timing.get("end_to_end_seconds"),
            "final_sampling_seconds": timing.get("components_seconds", {}).get("final_sampling"),
            "training_evaluations": (resources.get("training") or {}).get("objective_evaluations"),
            "training_shots": (resources.get("training") or {}).get("shots"),
            "optimizer_updates": (qaoa.get("optimizer_run") or {}).get("completed_updates"),
            "final_shots": (resources.get("final") or {}).get("shots"), "selected_split_hits": selected.get("count"),
            "selected_split": selected.get("bitstring"), "selected_graph_cost": selected.get("cost"),
            "expected_graph_cost": (qaoa.get("exact_probability_expectation") or {}).get("value"),
            "optimal_split_hits": None, "exact_best_graph_cost": None, "graph_cost_gap": None,
            "uniform_optimal_hits": None, "uniform_selected_cost": None, "uniform_hit_probability": None,
            "source_run_id": (configuration.get("parameters") or {}).get("source_run_id"),
            "backend": (configuration.get("execution") or {}).get("backend")}


def _graph_reference(record, penalty, shots, seed):
    saved = record["outputs"]["graph"]
    graph = WeightedGraph(tuple(saved["sample_ids"]), np.asarray(saved["weights"]))
    exact = exact_solve(graph, penalty)
    targets = {canonical_partition(bits) for bits in exact.best_valid_minimizers}
    indices = np.random.default_rng(seed).integers(1 << exact.n, size=shots)
    uniform = decode_counts(indices_to_counts(indices, exact.n), graph, penalty)
    hits = sum(part.count for part in uniform.partitions if part.bitstring in targets)
    return targets, {"exact_best_graph_cost": exact.best_valid_cost, "uniform_optimal_hits": hits,
                     "uniform_selected_cost": None if uniform.selected is None else uniform.selected.cost,
                     "uniform_hit_probability": 1 - (1 - len(exact.best_valid_minimizers) / (1 << exact.n))**shots}


def _case_rows(case, config, fits, data, labels, scoring, dataset, solver, noises, root, output):
    features, fit = fits[case.scaling, case.representation]
    seed = config["kmeans_seed"]
    if features is None:
        for method in METHODS:
            for condition in _conditions(case, method, config, noises):
                yield _row(case, method, condition, seed, reason=fit["reason"] or "representation_fit_failed")
        return

    original = select_subset(data, case.samples, case.subset_seed)
    projected = select_subset(features, case.samples, case.subset_seed)
    assert projected.sample_ids == original.sample_ids
    shared = dict(dataset={**dataset, "selection": {"n_samples": case.samples, "seed": case.subset_seed,
                                                     "labels_used": False}},
                  representation_metadata={"study": output.name, "scaling": case.scaling,
                                           "representation": case.representation, "fit_rows": len(data.sample_ids),
                                           "qpca_seed": fit.get("seed")},
                  evaluation_space=EvaluationSpace(scoring.transform(original), scoring), evaluation_labels=labels,
                  shared_setup_seconds=fit["seconds"], project_root=root, output_dir=output / "runs")

    classical = KMeansConfig(random_state=seed)
    graph_config = GraphConfig(**solver["graph"])
    yield _row(case, "kmeans", "ideal", seed, run_kmeans_experiment(projected, config=classical, **shared))
    yield _row(case, "spectral", "ideal", seed, run_spectral_experiment(
        projected, config=SpectralConfig(kmeans=classical), graph_config=graph_config, **shared,
    ))

    condition = next(entry for entry in solver["conditions"] if entry["name"] == "ideal_finite_shot")
    q = solver["qaoa"]
    seeds = solver["repeats"][0]
    root_seed = optimizer_run_seed(seeds["qaoa_seed"], case.subset_seed)
    optimizer_seed = optimizer_run_seed(seeds["optimizer_seed"], case.subset_seed)
    qaoa = QAOAConfig(p=q["p"], penalty=q["penalty"], final_shots=q["final_shots"], seed=root_seed,
                      optimization_shots=condition["optimization_shots"])
    frozen = QAOAConfig(p=qaoa.p, penalty=qaoa.penalty, final_shots=qaoa.final_shots, seed=root_seed)
    budget = OptimizationBudget(condition["max_objective_evaluations"], condition["max_shots"])
    qaoa_shared = {**shared, "graph_config": graph_config, "statevector_backend": config["statevector_backend"],
                   "record_partition_counts": True}
    reference = None

    def row_for(method, name, record):
        nonlocal reference
        row = _row(case, method, name, seed, record)
        if record["outputs"].get("graph") and reference is None:
            reference = _graph_reference(record, qaoa.penalty, qaoa.final_shots, root_seed)
        if reference is not None:
            targets, diagnostics = reference
            row.update(diagnostics)
            counts = (record["outputs"].get("qaoa") or {}).get("partition_counts")
            if counts is not None:
                row["optimal_split_hits"] = sum(counts.get(bits, 0) for bits in targets)
            if row["selected_graph_cost"] is not None:
                row["graph_cost_gap"] = row["selected_graph_cost"] - row["exact_best_graph_cost"]
        return row

    for optimizer_settings in solver["optimizers"]:
        optimizer = OptimizerConfig(**optimizer_settings, seed=optimizer_seed)
        method = optimizer.method
        ideal = run_qaoa_experiment(projected, config=qaoa, optimizer=optimizer, budget=budget,
                                    initial_parameters=np.asarray(q["initial_parameters"]), **qaoa_shared)
        yield row_for(method, "ideal", ideal)
        angles = (ideal["outputs"].get("qaoa") or {}).get("parameters")
        for name in _conditions(case, method, config, noises)[1:]:
            if angles is None:
                yield _row(case, method, name, seed, reason="ideal_run_did_not_return_angles")
                continue
            replay = run_qaoa_experiment(projected, config=frozen, parameters=np.asarray(angles), noise=noises[name],
                                         parameter_source_run_id=ideal["run_id"], **qaoa_shared)
            yield row_for(method, name, replay)


def format_benchmark_rows(rows):
    """Format the report and notebook table from raw benchmark attempt rows."""
    def format_score(value):
        return "Unavailable" if value in (None, "") else f"{float(value):.3f}"

    def format_time(seconds):
        return "—" if seconds in (None, "") else f"{float(seconds) * 1000:.2f}"

    formatted = []
    for row in rows:
        method = "Spectral clustering" if row["method"] == "Spectral" else row["method"].replace("QAOA + ", "QAOA with ")
        condition = CONDITION_LABELS[row["condition"]] if method.startswith("QAOA with ") else "Classical"
        partition_time = format_time(row["end_to_end_seconds"]) if row["condition"] == "ideal" else "—"
        formatted.append((
            SCALING_LABELS[row["scaling"]], REPRESENTATION_LABELS[row["representation"]], int(row["samples"]),
            int(row["subset_seed"]), method, condition, format_score(row["silhouette"]), format_score(row["ari"]),
            partition_time, format_time(row["final_sampling_seconds"]), row["status"].capitalize(),
        ))
    return formatted


def _write_report(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# WDBC extended benchmark\n\n"
                     "Each row is one run. **Time to partition** covers preprocessing through clustering for the no-noise runs. "
                     "Use **Final QAOA sampling and decoding** to compare timing across QAOA noise conditions. "
                     "The noise runs reuse angles from the matching ideal simulation.\n\n"
                     "An em dash indicates an inapplicable or missing time. ARI is unavailable when the subset contains only "
                     "one diagnosis class. See the [detailed run CSV](runs.csv) for missing-score reasons, training work, "
                     "and exact-optimum diagnostics.\n\n")
        stream.write("| " + " | ".join(BENCHMARK_TABLE_COLUMNS) + " |\n|---|---|---:|---:|---|---|---:|---:|---:|---:|---|\n")
        for fields in format_benchmark_rows(rows):
            stream.write("| " + " | ".join(map(str, fields)) + " |\n")


def run_extended_benchmark(project_root, *, data_path=None, output=None, pilot=False):
    """Run the benchmark and return its output directory, attempt rows, and manifest."""
    root = Path(project_root).resolve()
    load = lambda name: load_comparison_config(root / "configs" / f"{name}.json")
    config, solver, qpca, noise_config = (load(name) for name in (
        "extended_benchmark", "optimizer_comparison", "full_feature_pca", "noise_experiments",
    ))
    cases = plan_cases(config, pilot=pilot)
    if tuple(optimizer["method"] for optimizer in solver["optimizers"]) != METHODS[2:]:
        raise ValueError("the optimizer protocol must supply COBYLA, SPSA, and Adam in order")
    dataset = solver["dataset"]
    data_path = Path(data_path).resolve() if data_path else root / dataset["path"]
    if file_sha256(data_path) != dataset["sha256"]:
        raise ValueError("WDBC data checksum does not match the benchmark dataset")
    data, labels = load_wdbc(data_path)
    noises = _noise_conditions(noise_config)
    qml.device(config["statevector_backend"], wires=1)  # Check availability before the batch.
    start = perf_counter()
    output = Path(output).resolve() if output else root / "results" / "extended_benchmark" / f"study-{uuid4().hex}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output}", flush=True)
    with threadpool_limits(limits=1):
        # The shared scoring space and the z-score representations fit the same full dataset.
        zscore_fit = prepare_full_pca(data, "zscore")
        scoring = zscore_fit[1]
        fits = _prepare_representations(data, cases, config, qpca, zscore_fit=zscore_fit)
        versions = software_versions()
        if config["statevector_backend"] == "lightning.qubit":
            versions["pennylane-lightning"] = version("pennylane-lightning")
        manifest = {"config": config, "optimizer_protocol": solver, "qpca_protocol": qpca,
                    "noise_protocol": noise_config, "dataset": dataset, "pilot": pilot,
                    "code": code_provenance(root), "versions": versions,
                    "fits": {f"{scale}/{rep}": info for (scale, rep), (_, info) in fits.items()}}
        (output / "study.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        rows = []
        with (output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(_row(cases[0], METHODS[0], "ideal", config["kmeans_seed"])))
            writer.writeheader()
            for index, case in enumerate(cases, 1):
                for row in _case_rows(case, config, fits, data, labels, scoring, dataset, solver, noises, root, output):
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                print(f"{index}/{len(cases)} {case.scaling} {case.representation} n={case.samples} seed={case.subset_seed}: "
                      f"{len(rows)} attempts recorded", flush=True)
    expected = sum(len(_conditions(case, method, config, noises)) for case in cases for method in METHODS)
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} attempts, recorded {len(rows)}")
    _write_report(output / "benchmark_table.md", rows)
    manifest.update(configurations=len(cases) * len(METHODS), attempts=len(rows),
                    status_counts=dict(Counter(row["status"] for row in rows)), elapsed_seconds=perf_counter() - start)
    (output / "study.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(manifest["status_counts"], flush=True)
    return output, rows, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="path to the checksum-verified WDBC file")
    parser.add_argument("--output", type=Path, help="fresh output directory")
    parser.add_argument("--pilot", action="store_true", help="run range + QPCA at 8 and z-score + no PCA at 16")
    args = parser.parse_args()
    run_extended_benchmark(Path.cwd(), data_path=args.data, output=args.output, pilot=args.pilot)


if __name__ == "__main__":
    main()
