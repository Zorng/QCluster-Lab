"""Frozen-angle QAOA noise comparison and WDBC replay (Notebook 17)."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from .data import FeatureData, load_wdbc, select_subset
from .experiments import prepare_representation
from .graphs import GraphConfig, build_similarity_graph
from .noise import GateNoise, QAOANoise, ReadoutError
from .qaoa import QAOAConfig, run_qaoa_experiment
from .run_records import feature_identity, load_run

_SOURCE_FIELDS = ("phase", "condition", "subset_seed", "repeat", "optimizer")


def _run_condition_batches(root, output, settings, protocol_digest, case,
                           features, dataset, *, parameters, p, penalty, graph_config,
                           scaling=None, pca_components=None, parameter_source_run_id=None):
    shots = settings["final_shots"]
    readout = tuple(ReadoutError(**row) for row in settings["readout_noise"]["wires"])
    n = len(features.sample_ids)
    if n > len(readout):
        raise ValueError("The configured readout table does not cover all wires")
    conditions = {
        "Ideal": None,
        "Gate only": QAOANoise(gate=GateNoise(**settings["gate_noise"])),
        "Readout only": QAOANoise(readout=readout[:n], readout_source=settings["readout_noise"]["source"]),
    }
    seeds = settings["measurement_root_seeds"]
    parameters = np.asarray(parameters, dtype=float)
    rows = []
    for condition, noise in conditions.items():
        for seed in seeds:
            record = run_qaoa_experiment(
                features, dataset=dataset, config=QAOAConfig(p=p, penalty=penalty, final_shots=shots, seed=seed),
                graph_config=graph_config, parameters=parameters,
                scaling=scaling, pca_components=pca_components,
                representation_metadata={"study": settings["name"], "case": case, "protocol_sha256": protocol_digest},
                noise=noise, parameter_source_run_id=parameter_source_run_id,
                output_dir=output / "runs", project_root=root,
            )
            qaoa = record["outputs"].get("qaoa", {})
            exact = qaoa.get("exact_probability_expectation") or {}
            sampled = qaoa.get("final_sampling") or {}
            selected = sampled.get("selected") or {}
            timing = record["timing"]
            validity = record["validity"]
            rows.append({
                "condition": condition,
                "run_id": record["run_id"],
                "parameter_source_run_id": parameter_source_run_id,
                "measurement_root_seed": seed,
                "final_sampling_seed": record["seeds"]["final_sampling"],
                "subset_seed": dataset.get("selection", {}).get("seed"),
                "status": record["status"],
                "outcome": "failed" if record["status"] == "failed" else ("valid" if validity["valid"] else "invalid"),
                "reason": record["failure_reason"] or validity["reason"],
                "exact_distribution": exact.get("distribution"),
                "exact_expectation": exact.get("value"),
                "sampled_mean_cost": sampled.get("sampled_mean_cost"),
                "selected_assignment_cost": selected.get("cost"),
                "valid_shots": sampled.get("valid_shots"),
                "final_circuit_executions": record["resources"]["final"]["circuit_executions"],
                "final_shots": record["resources"]["final"]["shots"],
                "final_sampling_seconds": timing["components_seconds"].get("final_sampling"),
                "pipeline_seconds": timing["measured_pipeline_seconds"],
            })
    return rows, tuple(conditions)


def _summarize_batches(rows, conditions, output, case, tolerance):
    import pandas as pd

    rows = pd.DataFrame(rows)
    for column in ("exact_expectation", "sampled_mean_cost", "final_sampling_seconds"):
        rows[column] = pd.to_numeric(rows[column])
    ideal = rows.loc[rows["condition"].eq("Ideal"), "exact_expectation"].dropna()
    ideal_exact = ideal.iloc[0] if len(ideal) else np.nan
    rows["noise_shift_from_ideal"] = rows["exact_expectation"] - ideal_exact
    rows["sampling_error"] = rows["sampled_mean_cost"] - rows["exact_expectation"]
    rows.to_csv(output / f"{case}_attempts.csv", index=False)

    grouped = rows.groupby("condition", sort=False)
    counts = pd.crosstab(rows["condition"], rows["outcome"]).reindex(
        index=list(conditions), columns=["valid", "invalid", "failed"], fill_value=0
    )
    summary = counts.join(grouped.agg(
        exact_expectation=("exact_expectation", "first"),
        noise_shift_from_ideal=("noise_shift_from_ideal", "first"),
        mean_sampled_cost=("sampled_mean_cost", "mean"),
        sd_sampled_cost=("sampled_mean_cost", "std"),
        median_final_seconds=("final_sampling_seconds", "median"),
        max_final_seconds=("final_sampling_seconds", "max"),
        total_circuits=("final_circuit_executions", lambda counts: counts.sum(min_count=1)),
        total_shots=("final_shots", lambda counts: counts.sum(min_count=1)),
    ))
    summary.to_csv(output / f"{case}_summary.csv")
    for _, repeats in grouped:
        costs = repeats["exact_expectation"].dropna().to_numpy()
        if costs.size:
            np.testing.assert_allclose(costs, costs[0], rtol=0, atol=tolerance)
    return rows, summary, ideal_exact


def _plot_expectations(rows, summary, ideal_exact, conditions, output, case, n, shots):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter([], [], marker="D", color="#956310", label="Exact expectation")
    ax.scatter([], [], color="#276f8f", label="Finite-shot estimate")
    if np.isfinite(ideal_exact):
        ax.axhline(ideal_exact, linestyle="--", color="#666", label="Exact ideal reference")
    for index, condition in enumerate(conditions):
        batch = rows.loc[rows["condition"].eq(condition)]
        for offset, value in zip(np.linspace(-.14, .14, len(batch)), batch["sampled_mean_cost"]):
            if np.isfinite(value):
                ax.scatter(index + offset, value, color="#276f8f", alpha=.75)
        exact = summary.loc[condition, "exact_expectation"]
        if np.isfinite(exact):
            ax.scatter(index, exact, marker="D", color="#956310", zorder=3)
    ax.set_xticks(range(len(conditions)), list(conditions))
    ax.set_ylabel("Similarity-cut cost")
    ax.set_title(f"{case} | {n} wires, {shots} shots per repeat")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / f"{case}_expectations.png", dpi=150)
    plt.close(fig)


def _find_frozen_record(source_dir, target, *, mismatch):
    """Locate the single optimizer attempt named in the frozen replay protocol."""
    with (source_dir / "attempts.csv").open(encoding="utf-8", newline="") as handle:
        matches = [row for row in csv.DictReader(handle)
                   if all(row[field] == str(target[field]) for field in _SOURCE_FIELDS)]
    if len(matches) != 1:
        raise ValueError(mismatch)
    path = source_dir / "runs" / matches[0]["run_id"] / "record.json"
    return path, load_run(path)


def _rebuild_wdbc_inputs(path, source, *, mismatch):
    """Replay the saved sample order and feature transform, then rebuild the graph."""
    dataset = source["dataset"]
    selection = dataset["selection"]
    features, _ = load_wdbc(path)
    subset = select_subset(features, selection["n_samples"], selection["seed"])
    if (list(subset.sample_ids) != source["sample_ids"]
            or feature_identity(subset)["input_sha256"] != dataset["input_sha256"]):
        raise ValueError(mismatch)
    configuration = source["configuration"]
    preprocessing = configuration["representation"]
    graph_config = GraphConfig(**configuration["graph"])
    representation, fit = prepare_representation(
        subset, scaling=preprocessing["scaling"], pca_components=preprocessing["pca_components"],
        input_metadata=preprocessing["input_metadata"],
    )
    graph = build_similarity_graph(representation, graph_config, representation_metadata=fit)
    return subset, graph_config, graph


def _wdbc_case(source_dir, root, settings):
    target = settings["wdbc_source"]
    _, source = _find_frozen_record(source_dir, target,
                                    mismatch="Expected exactly one #48 attempt matching the configured source")
    configuration = source["configuration"]
    source_qaoa = configuration["qaoa"]
    dataset = source["dataset"]
    selection = dataset["selection"]
    if (source["status"] != "completed" or dataset["id"] != "wdbc"
            or selection["seed"] != target["subset_seed"] or source_qaoa["final_shots"] != settings["final_shots"]
            or configuration["optimizer"]["method"] != target["optimizer"]):
        raise ValueError("The source record does not match the frozen WDBC protocol")

    path = root / target["path"]
    if sha256(path.read_bytes()).hexdigest() != target["sha256"] or dataset["sha256"] != target["sha256"]:
        raise ValueError("WDBC checksum differs from the planned source")
    subset, graph_config, graph = _rebuild_wdbc_inputs(path, source, mismatch="The replay inputs differ from the #48 source")
    preprocessing = configuration["representation"]
    np.testing.assert_allclose(graph.weights, source["outputs"]["graph"]["weights"], rtol=0, atol=settings["probability_absolute_tolerance"])
    print(f"Replaying frozen angles from {source['run_id']} with subset seed {selection['seed']}.")
    return dict(
        features=subset, dataset=dataset, parameters=source["outputs"]["qaoa"]["parameters"],
        p=source_qaoa["p"], penalty=source_qaoa["penalty"], graph_config=graph_config,
        scaling=preprocessing["scaling"], pca_components=preprocessing["pca_components"],
        parameter_source_run_id=source["run_id"],
    )


def run_frozen_noise_study(project_root: str | Path, *, wdbc_source_dir: str | Path | None = None):
    """Run the fixture and optionally replay the verified Notebook 16 WDBC source."""
    root = Path(project_root).resolve()
    config_path = root / "configs/noise_experiments.json"
    config_bytes = config_path.read_bytes()
    settings = json.loads(config_bytes)
    protocol_digest = sha256(config_bytes).hexdigest()
    output = root / "results/noise_experiments" / f"study-{uuid4().hex}"
    output.mkdir(parents=True)
    (output / config_path.name).write_bytes(config_bytes)
    fixture = settings["fixture"]
    fixture_features = FeatureData(tuple(fixture["sample_ids"]), ("x", "y"), np.asarray(fixture["points"], dtype=float))

    def evaluate(case, inputs):
        batches, conditions = _run_condition_batches(root, output, settings, protocol_digest, case, **inputs)
        rows, summary, ideal_exact = _summarize_batches(
            batches, conditions, output, case, settings["probability_absolute_tolerance"],
        )
        _plot_expectations(rows, summary, ideal_exact, conditions, output, case,
                           len(inputs["features"].sample_ids), settings["final_shots"])
        return summary

    summaries = {"fixture": evaluate("fixture", {
        "features": fixture_features, "dataset": {"id": "synthetic_qaoa_noise_fixture"},
        "parameters": fixture["parameters"], "p": fixture["p"], "penalty": fixture["penalty"],
        "graph_config": GraphConfig(**fixture["graph"]),
    })}
    if wdbc_source_dir:
        if summaries["fixture"].loc["Gate only", "valid"] == 0:
            raise RuntimeError("Resolve the fixture gate-noise run before replaying WDBC")
        inputs = _wdbc_case(root / wdbc_source_dir, root, settings)
        summaries["wdbc"] = evaluate("wdbc", inputs)
    return output, summaries
