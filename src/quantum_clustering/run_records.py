"""Run-record v1 collection, validation, exports, and optional plots."""

from __future__ import annotations

from hashlib import sha256
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping
import csv
import json
import platform
import re
import subprocess

import numpy as np

from .data import FeatureData
from .interfaces import (
    RUN_RECORD_VERSION, OptimizerResult, ResourceUsage, RunRecord, SolverResult,
    _json_copy, validate_representation,
)

RESOURCE_FIELDS = tuple(ResourceUsage.__dataclass_fields__)
RESOURCE_PHASES = ("training", "final", "diagnostic")


def feature_identity(data: FeatureData) -> dict[str, Any]:
    """Hash ordered IDs, ordered columns, shape, and canonical little-endian values."""
    return _feature_identity(validate_representation(data))


def _feature_identity(checked: FeatureData) -> dict[str, Any]:
    description = {"sample_ids": list(checked.sample_ids), "feature_names": list(checked.feature_names),
                   "shape": list(checked.X.shape), "dtype": "float64-little-endian"}
    digest = sha256(json.dumps(description, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\0")
    digest.update(np.asarray(checked.X, dtype="<f8").tobytes(order="C"))
    return {**description, "input_sha256": digest.hexdigest()}


def code_provenance(project_root: str | Path) -> dict[str, Any]:
    """Inspect local Git only; include untracked source files in the content digest."""
    result: dict[str, Any] = {"commit": None, "dirty": None, "source_sha256": None}

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(project_root), *args], stderr=subprocess.PIPE)

    try:
        root = Path(git("rev-parse", "--show-toplevel").decode("utf-8").strip())
        result["commit"] = git("rev-parse", "HEAD").decode("ascii").strip()
        result["dirty"] = bool(git("status", "--porcelain=v1", "--untracked-files=all"))
        paths = sorted(set(git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\0")) - {b""})
        digest = sha256()
        for relative in paths:
            path = root / relative.decode("utf-8")
            digest.update(relative + b"\0")
            if path.is_symlink():
                digest.update(b"symlink\0" + str(path.readlink()).encode("utf-8"))
            elif path.is_file():
                digest.update(b"file\0" + sha256(path.read_bytes()).digest())
            else:
                digest.update(b"missing\0")
        result["source_sha256"] = digest.hexdigest()
    except (OSError, subprocess.CalledProcessError, UnicodeError) as exc:
        result["provenance_error"] = f"{type(exc).__name__}: local Git provenance unavailable"
    return result


def software_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("quantum-clustering", "scikit-learn", "scipy", "threadpoolctl", "pandas", "matplotlib", "pennylane"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _nonnegative(value: Any, name: str, *, integer: bool = False) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be nonnegative and finite, or null")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer or null")


def validate_run_record(record: RunRecord) -> RunRecord:
    """Validate the shared shape and important cross-field invariants; copy to JSON types."""
    value = _json_copy(record)
    if set(value) != RunRecord.__required_keys__ or value["schema_version"] != RUN_RECORD_VERSION:
        raise ValueError("unsupported or incomplete run-record schema")
    if type(value["schema_version"]) is not int:
        raise ValueError("schema_version must be an integer")
    if value["kind"] not in ("fixture", "experiment") or value["status"] not in ("completed", "failed"):
        raise ValueError("unknown run kind or status")
    if not isinstance(value["run_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value["run_id"]):
        raise ValueError("run_id must be a safe single directory name")
    ids = value["sample_ids"]
    if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be ordered unique nonempty strings")
    for key in ("code", "dataset", "configuration", "seeds", "versions", "outputs", "validity",
                "resources", "timing", "metrics", "reuse"):
        if not isinstance(value[key], dict):
            raise ValueError(f"{key} must be an object")
    if value["code"].get("dirty") is not None and type(value["code"]["dirty"]) is not bool:
        raise ValueError("Git dirty state must be boolean or null")
    if not isinstance(value["dataset"].get("id"), str) or not value["dataset"]["id"]:
        raise ValueError("dataset identity is required")
    validity = value["validity"].get("valid")
    if validity is not None and type(validity) is not bool:
        raise ValueError("validity must be boolean or null")
    for name, seed in value["seeds"].items():
        if seed is not None and type(seed) is not int:
            raise ValueError(f"seed {name} must be an integer or null")
    if any(version is not None and not isinstance(version, str) for version in value["versions"].values()):
        raise ValueError("software versions must be strings or null")
    for phase in (*RESOURCE_PHASES, "total"):
        counters = value["resources"].get(phase)
        if not isinstance(counters, dict) or set(counters) != set(RESOURCE_FIELDS):
            raise ValueError(f"missing resource counters for {phase}")
        for key, count in counters.items():
            _nonnegative(count, key, integer=True)
        if phase in RESOURCE_PHASES and any(count is None for count in counters.values()):
            reason = value["resources"].get("unavailable", {}).get(phase)
            if not isinstance(reason, str) or not reason:
                raise ValueError("unavailable resource counters need an explanation")
    for key in RESOURCE_FIELDS:
        parts = [value["resources"][phase][key] for phase in RESOURCE_PHASES]
        expected = None if any(v is None for v in parts) else sum(parts)
        if value["resources"]["total"][key] != expected:
            raise ValueError("resource totals do not match their stages")
    timing = value["timing"]
    if timing.get("boundary") != "preprocessing_to_partition_v1":
        raise ValueError("unknown timing boundary")
    for key in ("end_to_end_seconds", "measured_pipeline_seconds", "shared_setup_seconds",
                "metrics_seconds", "diagnostic_seconds"):
        _nonnegative(timing.get(key), key)
    if not isinstance(timing.get("components_seconds"), dict):
        raise ValueError("components_seconds must be an object")
    for name, seconds in timing["components_seconds"].items():
        _nonnegative(seconds, name)
    if timing.get("measured_pipeline_seconds") is not None and timing.get("shared_setup_seconds") is not None:
        if timing.get("end_to_end_seconds") is None or not np.isclose(
            timing["end_to_end_seconds"], timing["measured_pipeline_seconds"] + timing["shared_setup_seconds"],
        ):
            raise ValueError("end-to-end timing does not include the declared shared setup")
    for name, metric in value["metrics"].items():
        if not isinstance(metric, dict) or "value" not in metric or "reason" not in metric:
            raise ValueError(f"metric {name} needs a value and reason")
        score = metric["value"]
        if score is None:
            if not isinstance(metric["reason"], str) or not metric["reason"]:
                raise ValueError("an unavailable metric needs a reason")
        elif isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score):
            raise ValueError("metric values must be finite numbers or null")
    solver = value["outputs"].get("solver")
    if solver is not None:
        if not isinstance(solver, dict) or not {"sample_ids", "labels", "status", "n_clusters", "reason",
                                               "objective_value", "valid"}.issubset(solver):
            raise ValueError("solver output is incomplete")
        try:
            parsed = SolverResult(tuple(solver["sample_ids"]), None if solver["labels"] is None else tuple(solver["labels"]),
                                  solver["status"], solver["n_clusters"], solver["reason"], solver["objective_value"])
        except (TypeError, KeyError) as exc:
            raise ValueError("malformed solver output") from exc
        if type(solver["valid"]) is not bool:
            raise ValueError("solver validity must be boolean")
        if parsed.sample_ids != tuple(ids) or solver["valid"] != parsed.valid:
            raise ValueError("solver IDs or validity do not match the record")
        if value["validity"].get("valid") != parsed.valid:
            raise ValueError("record and solver validity disagree")
    elif value["status"] == "completed":
        raise ValueError("completed runs need a solver output")
    optimizer = value["outputs"].get("optimizer")
    if optimizer is not None:
        try:
            OptimizerResult(tuple(optimizer["parameter_names"]), optimizer["parameters"], optimizer["loss"],
                            optimizer["status"], optimizer["termination_reason"], ResourceUsage(**optimizer["resources"]))
        except (TypeError, KeyError) as exc:
            raise ValueError("optimizer output is incomplete or malformed") from exc
    if value["status"] == "failed" and (not isinstance(value["failure_reason"], str) or not value["failure_reason"]):
        raise ValueError("failed runs need a failure reason")
    if value["status"] == "completed" and (solver["status"] != "completed" or value["failure_reason"] is not None):
        raise ValueError("completed run status contradicts its output")
    if value["reuse"] != {"reused": False, "source_run_id": None, "cache_key": None}:
        raise ValueError("this runner version supports fresh runs only")
    return value


METHOD_IDS = {"direct_kmeans": "kmeans", "spectral_clustering_njw": "spectral", "qaoa_similarity_cut": "qaoa"}


def method_of(record: Mapping[str, Any]) -> str:
    """Short method id of a record (``kmeans``, ``spectral``, ``qaoa``); ``fixture`` for fixture runs."""
    method = record["configuration"].get("method")
    if method in METHOD_IDS:
        return METHOD_IDS[method]
    if method is None and record.get("kind") == "fixture":
        return "fixture"
    return str(method) if method is not None else "unknown"


def summary_rows(records: Iterable[RunRecord]) -> list[dict[str, Any]]:
    """One row per attempt, including invalid, failed, and unavailable scores."""
    return [_summary_row(validate_run_record(record)) for record in records]


def _summary_row(record: RunRecord) -> dict[str, Any]:
    optimizer = record["outputs"].get("optimizer") or {}
    solver = record["outputs"].get("solver") or {}
    partition = record["outputs"].get("partition") or {}
    row = {"run_id": record["run_id"], "kind": record["kind"], "method": method_of(record),
               "dataset": record["dataset"]["id"],
               "status": record["status"], "valid": record["validity"].get("valid"),
               "reason": record["failure_reason"] or record["validity"].get("reason"),
               "end_to_end_seconds": record["timing"].get("end_to_end_seconds"),
               "metrics_seconds": record["timing"].get("metrics_seconds"),
               "quality_valid": partition.get("valid"), "quality_reason": partition.get("reason"),
               "cluster_sizes": None if partition.get("cluster_sizes") is None else json.dumps(partition["cluster_sizes"], sort_keys=True),
               "observed_clusters": partition.get("observed_clusters"), "singleton_count": partition.get("singleton_count"),
               "optimizer_loss": optimizer.get("loss"), "assignment_cost": solver.get("objective_value"),
               "termination_reason": optimizer.get("termination_reason"),
               "code_commit": record["code"].get("commit"), "code_dirty": record["code"].get("dirty"),
               "resource_notes": json.dumps(record["resources"].get("unavailable", {}), sort_keys=True),
               **record["resources"]["total"]}
    for name, metric in record["metrics"].items():
        row[f"metric_{name}"] = metric["value"]
        row[f"metric_{name}_reason"] = metric["reason"]
    return row


def _csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("x", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_records_csv(records: Iterable[RunRecord], path: str | Path) -> Path:
    """Full v1 records: nested objects/lists are JSON inside individual CSV cells."""
    rows = [_record_csv_row(validate_run_record(record)) for record in records]
    target = Path(path)
    _csv(target, rows, list(RunRecord.__annotations__))
    return target


def _record_csv_row(record: RunRecord) -> dict[str, Any]:
    return {key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list)) else value
            for key, value in record.items()}


def export_summary_csv(records: Iterable[RunRecord], path: str | Path) -> Path:
    rows = summary_rows(records)
    fields = list(dict.fromkeys(key for row in rows for key in row)) or ["run_id", "status", "valid", "reason"]
    target = Path(path)
    _csv(target, rows, fields)
    return target


def save_run(record: RunRecord, features: FeatureData, output_dir: str | Path) -> Path:
    """Create a fresh run directory; record.json is the final completion marker."""
    value = validate_run_record(record)
    checked = validate_representation(features, expected_ids=tuple(value["sample_ids"]))
    if value["dataset"].get("input_sha256") != _feature_identity(checked)["input_sha256"]:
        raise ValueError("saved input data does not match the recorded identity")
    return _save_validated_run(value, checked, output_dir)


def _save_validated_run(value: RunRecord, checked: FeatureData, output_dir: str | Path) -> Path:
    """Write a validated record and its already matched feature matrix."""
    directory = Path(output_dir) / value["run_id"]
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "input_features.csv").open("x", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["sample_id", *checked.feature_names])
        writer.writerows((sample_id, *row) for sample_id, row in zip(checked.sample_ids, checked.X))
    _csv(directory / "record.csv", [_record_csv_row(value)], list(RunRecord.__annotations__))
    summary = _summary_row(value)
    _csv(directory / "summary.csv", [summary], list(summary))
    with (directory / "record.json").open("x", encoding="utf-8") as target:
        json.dump(value, target, indent=2, allow_nan=False)
        target.write("\n")
    return directory


def load_run(path: str | Path) -> RunRecord:
    return validate_run_record(json.loads(Path(path).read_text(encoding="utf-8")))


def plot_run_summary(records: Iterable[RunRecord], path: str | Path) -> Path:
    """Plot every outcome and measured runtime; null times are labeled, not zeroed."""
    import matplotlib.pyplot as plt

    rows = summary_rows(records)
    if not rows:
        raise ValueError("at least one run is required for a summary plot")
    target = Path(path)
    if target.exists():
        raise FileExistsError(target)
    categories = ("valid", "invalid", "failed", "unchecked")
    colors = {"valid": "#287a55", "invalid": "#c47c15", "failed": "#b13d45", "unchecked": "#6c757d"}

    def category(row: dict[str, Any]) -> str:
        return "failed" if row["status"] == "failed" else (
            "valid" if row["valid"] is True else "invalid" if row["valid"] is False else "unchecked")

    kinds = [category(row) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(14, max(4, .55 * len(rows))), layout="constrained")
    try:
        counts = [kinds.count(kind) for kind in categories]
        axes[0].barh(categories, counts, color=[colors[k] for k in categories])
        axes[0].set_xlabel("Number of attempts")
        axes[0].set_xticks(range(max(counts) + 1))
        axes[0].set_title("All outcomes retained")
        for index, count in enumerate(counts):
            axes[0].text(count + .03, index, str(count), va="center")
        for index, (row, kind) in enumerate(zip(rows, kinds)):
            seconds = row["end_to_end_seconds"]
            if seconds is None:
                axes[1].text(0, index, "not measured", va="center")
            else:
                axes[1].barh(index, seconds, color=colors[kind])
        axes[1].set_yticks(range(len(rows)), [row["run_id"] for row in rows], fontsize=8)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("End-to-end seconds")
        axes[1].set_title("Fixture overhead" if all(r["kind"] == "fixture" for r in rows) else "Recorded pipeline time")
        figure.suptitle("Run outcomes and timing (not a clustering-quality comparison)")
        figure.savefig(target, dpi=150)
    finally:
        plt.close(figure)
    return target
