"""Replay the declared #49 inputs and export the #60 diagnostic study."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from .data import FeatureData, load_wdbc, select_subset
from .experiments import prepare_representation
from .graphs import GraphConfig, build_similarity_graph
from .interfaces import ResourceUsage
from .noise import GateNoise, QAOANoise
from .run_records import code_provenance, feature_identity, load_run, software_versions
from .zne import ZNEConfig, run_zne_diagnostic


def _fixture(protocol):
    fixture = protocol["fixture"]
    features = FeatureData(tuple(fixture["sample_ids"]), ("x", "y"), np.array(fixture["points"], dtype=float))
    graph = build_similarity_graph(features, GraphConfig(**fixture["graph"]))
    return {"graph": graph, "parameters": fixture["parameters"], "p": fixture["p"], "penalty": fixture["penalty"],
            "dataset": {"id": "synthetic_qaoa_noise_fixture", **feature_identity(features)},
            "parameter_source": {"kind": "issue_49_configured_fixture"}}


def _wdbc(root, source_dir, protocol):
    target = protocol["wdbc_source"]
    fields = ("phase", "condition", "subset_seed", "repeat", "optimizer")
    with (source_dir / "attempts.csv").open(encoding="utf-8", newline="") as handle:
        matching = [row for row in csv.DictReader(handle) if all(row[field] == str(target[field]) for field in fields)]
    if len(matching) != 1:
        raise ValueError("expected exactly one matching #48 source attempt")
    source_file = source_dir / "runs" / matching[0]["run_id"] / "record.json"
    source = load_run(source_file)
    config = source["configuration"]
    qaoa = config["qaoa"]
    source_dataset = source["dataset"]
    selection = source_dataset["selection"]
    if (source["status"] != "completed" or source_dataset["id"] != "wdbc"
            or selection["n_samples"] != 8 or selection["seed"] != target["subset_seed"] or selection["labels_used"]
            or config["optimizer"]["method"] != target["optimizer"] or qaoa["final_shots"] != protocol["final_shots"]):
        raise ValueError("the source record differs from the declared #48 replay")
    path = root / target["path"]
    if target["sha256"] != source_dataset["sha256"] or sha256(path.read_bytes()).hexdigest() != target["sha256"]:
        raise ValueError("WDBC checksum differs from the frozen source")
    features, _ = load_wdbc(path)
    subset = select_subset(features, selection["n_samples"], selection["seed"])
    if list(subset.sample_ids) != source["sample_ids"] or feature_identity(subset)["input_sha256"] != source_dataset["input_sha256"]:
        raise ValueError("the replay IDs or feature values differ from the #48 source")
    preprocessing = config["representation"]
    representation, fit = prepare_representation(
        subset, scaling=preprocessing["scaling"], pca_components=preprocessing["pca_components"],
        input_metadata=preprocessing["input_metadata"],
    )
    graph = build_similarity_graph(representation, GraphConfig(**config["graph"]), representation_metadata=fit)
    if not np.allclose(graph.weights, source["outputs"]["graph"]["weights"], rtol=0,
                       atol=protocol["probability_absolute_tolerance"]):
        raise ValueError("the reconstructed graph differs from the #48 source")
    provenance = {"kind": "issue_48_run", "run_id": source["run_id"], "record_sha256": sha256(source_file.read_bytes()).hexdigest(),
                  "code": source["code"], **{field: target[field] for field in fields}}
    return {"graph": graph, "parameters": source["outputs"]["qaoa"]["parameters"], "p": qaoa["p"],
            "penalty": qaoa["penalty"], "dataset": {**source_dataset, "sample_ids": source["sample_ids"]},
            "parameter_source": provenance}


def _write_rows(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_zne_study(project_root: str | Path, wdbc_source_dir: str | Path | None = None):
    """Run the fixture, optionally replay WDBC, and write JSON and flat CSV evidence."""
    root = Path(project_root)
    config_path = root / "configs/zne_experiments.json"
    settings_bytes = config_path.read_bytes()
    settings = json.loads(settings_bytes)
    if settings["config_version"] != 1:
        raise ValueError("unsupported ZNE study configuration version")
    protocol_path = root / settings["issue_49_protocol"]
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    config = ZNEConfig(**settings["diagnostic"])
    noise = GateNoise(**protocol["gate_noise"])
    output = root / "results/zne_experiments" / f"study-{uuid4().hex}"
    output.mkdir(parents=True)
    (output / config_path.name).write_bytes(settings_bytes)
    (output / protocol_path.name).write_bytes(protocol_bytes)
    snapshots = {path.name: sha256(contents).hexdigest() for path, contents in (
        (config_path, settings_bytes), (protocol_path, protocol_bytes))}

    records = {}
    for case in ("fixture", "wdbc"):
        started = perf_counter()
        source_dir = None if wdbc_source_dir is None else root / wdbc_source_dir
        reason = None
        if case == "wdbc":
            if records["fixture"]["status"] != "completed":
                reason = "the four-qubit fixture did not complete"
            elif source_dir is None:
                reason = "set QCLUSTER_ZNE_SOURCE_DIR to the #48 evaluation directory"
        status = "skipped"
        if reason is None:
            try:
                inputs = _fixture(protocol) if case == "fixture" else _wdbc(root, source_dir, protocol)
                input_seconds = perf_counter() - started
                record = run_zne_diagnostic(**inputs, config=config, gate_noise=noise, project_root=root)
                record["timing"]["input_verification_seconds"] = input_seconds
            except Exception as exc:
                status, reason = "failed", f"{type(exc).__name__}: {exc}"
        if reason is not None:
            input_seconds = perf_counter() - started
            dataset = {"id": "synthetic_qaoa_noise_fixture"}
            if case == "wdbc":
                dataset = {"id": "wdbc", "replay_selector": protocol["wdbc_source"]}
            record = {"schema_version": 1, "kind": "frozen_qaoa_zne_diagnostic", "run_id": f"zne-{uuid4().hex}",
                      "status": status, "failure_reason": reason, "code": code_provenance(root),
                      "versions": software_versions(), "dataset": dataset,
                      "configuration": {**asdict(config), "noise": QAOANoise(gate=noise).to_dict()},
                      "resources": {"diagnostic": asdict(ResourceUsage()), "circuit_execution_attempts": 0},
                      "timing": {"boundary": "frozen_qaoa_expectation_diagnostic_v1", "setup_seconds": None,
                                 "diagnostic_seconds": None, "input_verification_seconds": input_seconds},
                      "outputs": {"exact_ideal_expectation": None, "fixture_unitary_max_errors": {},
                                  "summary": [], "circuit_stages": [], "repeats": []}}
        record.update(instance=case, protocol_snapshots_sha256=snapshots)
        records[case] = record
        (output / f"{case}.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")

    summaries, stages, batches = [], [], []
    for case, record in records.items():
        results = record["outputs"]
        trace = {"instance": case, "run_id": record["run_id"]}
        for row in results["summary"] or [{}]:
            summaries.append({**trace, "status": record["status"], "reason": record["failure_reason"],
                              "exact_ideal_expectation": results.get("exact_ideal_expectation"), **row})
        for row in results["circuit_stages"]:
            stages.append({**trace, **row, "gates": json.dumps(row["gates"])})
        for repeat in results["repeats"]:
            for row in repeat["samples"]:
                batches.append({**trace, "seed": repeat["seed"], **row,
                                "method_estimate": repeat["zne" if row["method"] == "ZNE" else "unmitigated"]})
    identifiers = ("instance", "run_id")
    _write_rows(output / "summary.csv", summaries, (*identifiers, "status", "reason", "exact_ideal_expectation",
                "method", "completed", "incomplete", "paired", "shots", "bias", "variance", "mae", "rmse"))
    _write_rows(output / "circuit_stages.csv", stages, (*identifiers, "condition", "scale", "status", "reason", "backend",
                "planned_gates", "gates", "depolarizing_channels", "circuit_execution_attempts", "circuit_executions",
                "expectation", "seconds"))
    _write_rows(output / "shot_batches.csv", batches, (*identifiers, "seed", "method", "scale", "child_seed",
                "planned_shots", "shots", "estimate", "method_estimate", "status", "reason", "seconds"))
    return output, records
