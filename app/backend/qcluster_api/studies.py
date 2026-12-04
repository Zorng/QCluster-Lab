"""Read-only access to saved notebook studies (Issue #65).

The notebooks write these studies under ``results/`` (Git-ignored). They are *not* clustering run
records and the API never runs them: it reads what a notebook saved, reports what is there, and
serves an allow-listed set of files. Nothing is recomputed and no missing value is invented: a
study whose files are absent, unreadable or inconsistent is reported with that status and reason.

Kinds and where each notebook writes:

| kind              | notebook | folder under results/                        | entry point       |
|-------------------|----------|----------------------------------------------|-------------------|
| full_feature_pca  | 20       | full_feature_pca/                            | comparison.json   |
| zne               | 21       | zne_experiments/study-<hex>/                 | fixture.json, wdbc.json |
| pca_clustering    | 22       | full_feature_pca_clustering/study-<hex>/     | study.json (manifest, relative paths) |
| two_feature_pca   | 05       | pca_comparison/                              | comparison.json (earlier two-feature study) |
| optimizer_comparison | 16    | optimizer_comparison/evaluation-<hex>/       | summary.csv, attempts.csv, optimizer_comparison.json |
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .contract import EXPORT_FILES, public_record, scrub_text

KINDS: dict[str, dict[str, Any]] = {
    "full_feature_pca": {
        "title": "Full-feature PCA subspaces (classical vs measured)", "notebook": "20_full_feature_pca_comparison.ipynb",
        "folder": "full_feature_pca", "per_study_folders": False,
        "description": "Classical PCA and measured (quantum-assisted) PCA subspaces of all 30 WDBC features, k = 2 and 4.",
    },
    "zne": {
        "title": "Frozen-parameter QAOA zero-noise extrapolation", "notebook": "21_zne_experiments.ipynb",
        "folder": "zne_experiments", "per_study_folders": True,
        "description": "Unmitigated vs ZNE estimates of the expected QAOA cost under synthetic gate noise, scored against the exact ideal value.",
    },
    "pca_clustering": {
        "title": "Full-feature PCA through clustering (#61)", "notebook": "22_full_feature_pca_clustering.ipynb",
        "folder": "full_feature_pca_clustering", "per_study_folders": True,
        "description": "K-Means, spectral clustering and QAOA on matched classical vs quantum-assisted PCA representations.",
    },
    "optimizer_comparison": {
        "title": "QAOA optimizers compared (COBYLA, SPSA, Adam)", "notebook": "16_optimizer_comparison.ipynb",
        "folder": "optimizer_comparison", "per_study_folders": True, "folder_glob": "evaluation-*/", "folder_pattern": r"^(evaluation|development)-[0-9a-f]{32}$",
        "description": "Matched QAOA runs on the same subsets and repeats, trained by COBYLA, SPSA and Adam, under exact and finite-shot training.",
    },
    "two_feature_pca": {
        "title": "Two-feature PCA demonstration (earlier study)", "notebook": "05_pca_comparison.ipynb",
        "folder": "pca_comparison", "per_study_folders": False,
        "description": "The earlier two-feature, one-component comparison. Not the full-feature study.",
    },
}
STUDY_FOLDER = re.compile(r"^study-[0-9a-f]{32}$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MEDIA = {".json": "application/json", ".csv": "text/csv", ".png": "image/png"}
# zne.py writes completed diagnostics as qaoa_zne_diagnostic; zne_study.py writes skipped/failed ones as
# frozen_qaoa_zne_diagnostic (docs/zne_protocol.md names only the latter). Both are the same v1 record.
ZNE_KINDS = ("qaoa_zne_diagnostic", "frozen_qaoa_zne_diagnostic")
ZNE_FILES = ("fixture.json", "wdbc.json", "summary.csv", "circuit_stages.csv", "shot_batches.csv",
             "zne_experiments.json", "noise_experiments.json", "fixture_diagnostic.png", "wdbc_diagnostic.png")


class StudyError(Exception):
    """A study (or one of its files) cannot be read as saved. ``status`` is malformed or incomplete."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status, self.reason = status, reason


# ---- small, strict readers --------------------------------------------------------------------------
def _json(path: Path) -> Any:
    if not path.is_file():
        raise StudyError("incomplete", f"{path.name} is missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StudyError("malformed", f"{path.name} is not valid JSON ({exc})") from exc


def _number(text: str | None) -> float | int | None:
    if text is None or text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() and "." not in text and "e" not in text.lower() else value


def _csv(path: Path, numeric: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    if not path.is_file():
        raise StudyError("incomplete", f"{path.name} is missing")
    try:
        with path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise StudyError("malformed", f"{path.name} is not a readable CSV ({exc})") from exc
    for row in rows:
        for key in numeric:
            if key in row:
                row[key] = _number(row[key])
        for key, value in row.items():
            if value == "":
                row[key] = None
    return rows


def _need(mapping: Any, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(mapping, dict):
        raise StudyError("malformed", f"{where} is not an object")
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise StudyError("malformed", f"{where} lacks {', '.join(missing)}")


def _saved_at(path: Path) -> str | None:
    """The file's modification time: when it was saved on this server, not when the study ran."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except OSError:
        return None


def _overall(statuses: list[str]) -> str:
    if statuses and all(s == "completed" for s in statuses):
        return "completed"
    return "partial" if any(s == "completed" for s in statuses) else "failed"


# ---- per-kind readers: each returns (header, result, artifacts) --------------------------------------
def _read_full_feature_pca(folder: Path) -> tuple[dict, dict, list[str]]:
    data = _json(folder / "comparison.json")
    _need(data, ("study_id", "configuration", "runs", "summary"), "comparison.json")
    components = []
    for k, summary in sorted(data["summary"].items(), key=lambda item: int(item[0])):
        runs = [r for r in data["runs"] if str(r.get("k")) == k]
        classical = next((r["metrics"] for r in runs if r.get("metrics")), None)
        components.append({
            "k": int(k), "attempted": summary.get("attempted"), "completed": summary.get("completed"),
            "failed": summary.get("failed"), "reasons": summary.get("reasons", []),
            "classical": {"captured_variance": classical["classical_captured_variance"] if classical else None,
                          "fit_seconds": runs[0].get("classical_fit_seconds") if runs else None,
                          "transform_seconds": runs[0].get("classical_transform_seconds") if runs else None,
                          "pipeline_seconds": runs[0].get("classical_pipeline_seconds") if runs else None},
            "fits": [_pca_fit(r) for r in runs],
        })
    statuses = [f["status"] for c in components for f in c["fits"]]
    header = {"study_id": data["study_id"], "status": _overall(statuses),
              "reason": None if _overall(statuses) == "completed" else f"{statuses.count('completed')} of {len(statuses)} fits completed",
              "code": data.get("code", {}), "versions": data.get("versions", {}),
              "dataset_sha256": data.get("dataset_sha256"), "configuration": data["configuration"],
              "configuration_sha256": data.get("configuration_sha256")}
    result = {"record_format": data.get("record_format"), "preparation_seconds": data.get("preparation_seconds"),
              "memory": data.get("memory"), "components": components,
              "notes": ["A measured subspace's basis is not ordered by individual eigenvalue: it is not a set of ordered classical axes.",
                        "Ideal simulation of one fixed input. Times are simulator time; measurement counts include rejected shots."]}
    return header, result, ["comparison.json", "metrics.csv", "variance.png"]


def _pca_fit(run: dict) -> dict:
    quantum = run.get("quantum") or {}
    diagnostics = quantum.get("diagnostics") or {}
    metrics = run.get("metrics") or {}
    return {"run_id": run.get("run_id"), "seed": run.get("seed"), "status": quantum.get("status", "missing"),
            "reason": quantum.get("reason"), "quantum_captured_variance": metrics.get("quantum_captured_variance"),
            "projector_distance": metrics.get("projector_distance"),
            "principal_angles_radians": metrics.get("principal_angles_radians"),
            "mean_pair_distance_absolute_error": metrics.get("mean_pair_distance_absolute_error"),
            "pipeline_seconds": run.get("quantum_pipeline_seconds"), "resources": quantum.get("resources"),
            "postselection_probability": diagnostics.get("postselection_probability"),
            "retained_mass": diagnostics.get("retained_mass"), "padding_leakage": diagnostics.get("padding_leakage"),
            "phase_bits": diagnostics.get("phase_bits"), "simulator_seconds": diagnostics.get("elapsed_seconds")}


def _read_zne(folder: Path) -> tuple[dict, dict, list[str]]:
    instances, first = [], None
    for name in ("fixture", "wdbc"):
        record = _json(folder / f"{name}.json")
        _need(record, ("kind", "run_id", "status", "outputs", "configuration"), f"{name}.json")
        if record["kind"] not in ZNE_KINDS:
            raise StudyError("malformed", f"{name}.json is a {record['kind']} record, not a ZNE diagnostic")
        first = first or record
        outputs, configuration = record["outputs"], record["configuration"]
        repeats = outputs.get("repeats") or []
        instances.append({
            "instance": name, "label": "Four-qubit fixture" if name == "fixture" else "Eight-sample WDBC replay",
            "run_id": record["run_id"], "status": record["status"], "reason": record.get("failure_reason"),
            "dataset": record.get("dataset"), "exact_ideal_expectation": outputs.get("exact_ideal_expectation"),
            "parameter_names": configuration.get("parameter_names"), "frozen_parameters": configuration.get("frozen_parameters"),
            "parameter_source": configuration.get("parameter_source"), "seeds": configuration.get("seeds"),
            "total_shots_per_seed": configuration.get("total_shots"), "noise": configuration.get("noise"),
            "summary": outputs.get("summary") or [], "stages": outputs.get("circuit_stages") or [],
            "repeats": len(repeats),
            "incomplete_repeats": [{"seed": r.get("seed"), "unmitigated_reason": r.get("unmitigated_reason"),
                                    "zne_reason": r.get("zne_reason")} for r in repeats
                                   if r.get("unmitigated_reason") or r.get("zne_reason")],
            "resources": record.get("resources"), "timing": record.get("timing"),
        })
    statuses = [i["status"] for i in instances]
    overall = _overall(statuses)
    header = {"study_id": folder.name, "status": overall,
              "reason": None if overall == "completed" else "; ".join(
                  f"{i['instance']}: {i['status']}" + (f" ({i['reason']})" if i["reason"] else "") for i in instances if i["status"] != "completed"),
              "code": first.get("code", {}), "versions": first.get("versions", {}), "dataset_sha256": None,
              "configuration": None, "configuration_sha256": None}
    result = {"instances": instances,
              "notes": ["These are estimates of the expected QAOA cost, not cluster assignments.",
                        "Synthetic gate noise in simulation (readout noise off); not hardware, not error correction."]}
    return header, result, [f for f in ZNE_FILES if (folder / f).is_file()]


PAIRED_NUMERIC = ("components", "planned_pairs", "classical_valid_pairs", "classical_invalid_pairs", "classical_failed_pairs",
                  "classical_not_attempted_pairs", "quantum_valid_pairs", "quantum_invalid_pairs", "quantum_failed_pairs",
                  "quantum_not_attempted_pairs", "silhouette_delta_n", "silhouette_delta_median", "silhouette_delta_min",
                  "silhouette_delta_max", "classical_silhouette_median", "quantum_silhouette_median", "ari_delta_n",
                  "ari_delta_median", "ari_delta_min", "ari_delta_max", "classical_ari_median", "quantum_ari_median",
                  "solver_seconds_delta_n", "solver_seconds_delta_median", "solver_seconds_delta_min",
                  "solver_seconds_delta_max", "classical_solver_seconds_median", "quantum_solver_seconds_median",
                  "partition_ari_n", "partition_ari_median", "partition_ari_min", "partition_ari_max")


def _read_pca_clustering(folder: Path) -> tuple[dict, dict, list[str]]:
    manifest = _json(folder / "study.json")
    _need(manifest, ("schema_version", "kind", "study_id", "status", "tables", "fit_records", "run_records"), "study.json")
    if manifest["kind"] != "full_feature_pca_clustering" or manifest["schema_version"] != 1:
        raise StudyError("malformed", f"study.json is {manifest['kind']} v{manifest['schema_version']}, not full_feature_pca_clustering v1")
    if manifest["study_id"] != folder.name:
        raise StudyError("malformed", f"study.json names {manifest['study_id']} but the folder is {folder.name}")
    tables = manifest["tables"]
    paired = _csv(folder / tables["paired_summary"], PAIRED_NUMERIC)
    attempts = _csv(folder / tables["attempts"], ("components", "subset_seed", "solver_seed", "solver_seconds", "silhouette", "ari"))
    configuration = _json(folder / manifest["config_path"]) if manifest.get("config_path") else None
    header = {"study_id": manifest["study_id"], "status": manifest["status"],
              "reason": None if manifest["status"] == "completed" else manifest.get("reason"),
              "code": manifest.get("code", {}), "versions": manifest.get("versions", {}),
              "dataset_sha256": (manifest.get("dataset") or {}).get("sha256"), "configuration": configuration,
              "configuration_sha256": manifest.get("configuration_sha256")}
    result = {
        "attempt_counts": manifest.get("attempt_counts"), "accounting": manifest.get("accounting"),
        "seeds": manifest.get("seeds"), "rotation_checks_passed": manifest.get("rotation_checks_passed"),
        "subsets": [{"seed": s.get("seed"), "sample_ids": s.get("sample_ids"), "sigma": (s.get("graph") or {}).get("sigma")}
                    for s in manifest.get("subsets", [])],
        "fits": manifest["fit_records"], "paired_summary": paired,
        "not_valid_attempts": [{k: a.get(k) for k in ("attempt_id", "components", "subset_seed", "method", "branch",
                                                      "representation_id", "status", "reason", "run_id")}
                               for a in attempts if a.get("status") != "valid"],
        "run_records": len(manifest["run_records"]),
        "notes": ["Pair deltas are quantum-assisted minus classical PCA. PCA fitting and measurement are charged once per fit, "
                  "separately from solver time.",
                  "Silhouette uses the scaled original 30 features; diagnoses are used only for ARI."],
    }
    artifacts = ["study.json", *([manifest["config_path"]] if manifest.get("config_path") else []),
                 *tables.values(), *(manifest.get("figures") or {}).values(),
                 *(f["record_path"] for f in manifest["fit_records"] if f.get("record_path")),
                 # each listed run record, and the runner's fixed exports saved beside it
                 *(f"{Path(r['path']).parent.as_posix()}/{name}" for r in manifest["run_records"] for name in EXPORT_FILES)]
    return header, result, artifacts


def _read_two_feature_pca(folder: Path) -> tuple[dict, dict, list[str]]:
    data = _json(folder / "comparison.json")
    _need(data, ("comparison_id", "configuration", "studies"), "comparison.json")
    summaries = _csv(folder / "summaries.csv", ("attempts", "successes", "failures", "unresolved", "count", "mean", "std_ddof0"))
    statuses = ["completed"] * len(data["studies"]) + ["skipped"] * len(data.get("skipped") or [])
    header = {"study_id": data["comparison_id"], "status": _overall(statuses),
              "reason": None if not data.get("skipped") else f"skipped: {data['skipped']}",
              "code": data.get("code", {}), "versions": data.get("versions", {}), "dataset_sha256": None,
              "configuration": data["configuration"], "configuration_sha256": data.get("configuration_sha256")}
    notes = sorted({s["comparison"].get("execution_note") for s in data["studies"] if s.get("comparison", {}).get("execution_note")})
    result = {"summaries": summaries, "skipped": data.get("skipped") or [],
              "notes": ["Earlier study: two original features, one retained component, 64 samples. Not the full-feature study.", *notes]}
    return header, result, ["comparison.json", "attempts.csv", "summaries.csv", "pca_comparison.png"]


OPTIMIZER_NUMERIC = ("attempts", "valid", "invalid", "failed", "silhouette", "silhouette_n", "ari", "ari_n",
                     "median_exact_expectation", "median_selected_assignment_cost", "median_evaluations",
                     "median_circuits", "median_shots", "median_optimizer_seconds")
ATTEMPT_NUMERIC = ("repeat", "subset_seed", "optimizer_seconds", "pipeline_seconds", "silhouette", "ari",
                   "training_circuit_executions", "training_shots", "final_circuits", "final_shots",
                   "selected_assignment_cost", "returned_angles_exact_expectation")


def _read_optimizer_comparison(folder: Path) -> tuple[dict, dict, list[str]]:
    configuration = _json(folder / "optimizer_comparison.json")
    _need(configuration, ("name", "optimizers", "conditions", "subsets"), "optimizer_comparison.json")
    summary = _csv(folder / "summary.csv", OPTIMIZER_NUMERIC)
    attempts = _csv(folder / "attempts.csv", ATTEMPT_NUMERIC)
    if not summary or "optimizer" not in summary[0]:
        raise StudyError("malformed", "summary.csv has no optimizer rows")
    failed = sum(row.get("failed") or 0 for row in summary)
    total = sum(row.get("attempts") or 0 for row in summary)
    status = "completed" if failed == 0 else "partial" if failed < total else "failed"
    keep = ("run_id", "condition", "optimizer", "subset_seed", "repeat", "status", "valid", "reason", "outcome", "termination",
            "optimizer_seconds", "pipeline_seconds", "training_circuit_executions", "training_shots", "final_circuits",
            "final_shots", "silhouette", "ari", "selected_assignment_cost", "returned_angles_exact_expectation")
    # The tables carry no provenance; every run record does (they come from one notebook run).
    provenance: dict[str, Any] = {}
    for attempt in attempts:
        record_file = folder / "runs" / str(attempt.get("run_id")) / "record.json"
        if record_file.is_file():
            try:
                provenance = json.loads(record_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                provenance = {}
            break
    header = {"study_id": folder.name, "status": status,
              "reason": None if status == "completed" else f"{failed} of {total} attempts failed",
              "code": provenance.get("code") or {}, "versions": provenance.get("versions") or {},
              "dataset_sha256": (configuration.get("dataset") or {}).get("sha256"),
              "configuration": configuration, "configuration_sha256": None}
    result = {"summary": summary, "attempts": [{k: a.get(k) for k in keep} for a in attempts],
              "conditions": [c["name"] for c in configuration["conditions"]],
              "notes": ["Every optimizer saw the same subsets, repeats and starting angles, so rows are matched comparisons.",
                        "Values are medians over attempts; runtime is optimizer (training) time in simulation."]}
    artifacts = ["optimizer_comparison.json", "summary.csv", "attempts.csv", "convergence.csv", "budget_preflight.csv",
                 "exact_diagnostics.csv", "convergence_exact_reference.png", "convergence_ideal_finite_shot.png",
                 *(f"runs/{a['run_id']}/{name}" for a in attempts if a.get("run_id") for name in EXPORT_FILES)]
    return header, result, [a for a in artifacts if (folder / a).is_file() or a.startswith("runs/")]


READERS: dict[str, Callable[[Path], tuple[dict, dict, list[str]]]] = {
    "full_feature_pca": _read_full_feature_pca, "zne": _read_zne,
    "pca_clustering": _read_pca_clustering, "two_feature_pca": _read_two_feature_pca,
    "optimizer_comparison": _read_optimizer_comparison,
}
ENTRY = {"full_feature_pca": "comparison.json", "zne": "fixture.json", "pca_clustering": "study.json",
         "two_feature_pca": "comparison.json", "optimizer_comparison": "summary.csv"}


class Studies:
    """Find, read and serve saved studies under one results directory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _folders(self, kind: str) -> list[Path]:
        spec = KINDS[kind]
        base = self.root / spec["folder"]
        if not spec["per_study_folders"]:
            return [base] if base.is_dir() else []
        if not base.is_dir():
            return []
        pattern = re.compile(spec.get("folder_pattern", STUDY_FOLDER.pattern))
        return sorted((p for p in base.iterdir() if p.is_dir() and pattern.match(p.name)), key=lambda p: p.name)

    def _read(self, kind: str, folder: Path) -> dict[str, Any]:
        """Header + result for one folder. Unreadable studies keep their folder ID and say why."""
        base = {"kind": kind, "title": KINDS[kind]["title"], "notebook": KINDS[kind]["notebook"],
                "location": str(folder.relative_to(self.root)).replace("\\", "/"),
                "saved_at": _saved_at(folder / ENTRY[kind])}
        try:
            header, result, artifacts = READERS[kind](folder)
        except StudyError as exc:
            return {**base, "study_id": folder.name, "status": exc.status, "reason": exc.reason, "code": {},
                    "versions": {}, "dataset_sha256": None, "configuration": None, "configuration_sha256": None,
                    "result": None, "artifacts": []}
        except (KeyError, TypeError, ValueError, AttributeError) as exc:     # a field of the wrong shape
            return {**base, "study_id": folder.name, "status": "malformed",
                    "reason": f"unexpected content ({type(exc).__name__}: {exc})", "code": {}, "versions": {},
                    "dataset_sha256": None, "configuration": None, "configuration_sha256": None,
                    "result": None, "artifacts": []}
        listed = []
        for path in dict.fromkeys(artifacts):              # keep order, drop duplicates
            file = folder / path
            listed.append({"path": path, "media_type": MEDIA.get(Path(path).suffix, "application/octet-stream"),
                           "bytes": file.stat().st_size if file.is_file() else None, "present": file.is_file()})
        return {**base, **header, "result": result, "artifacts": listed}

    def catalog(self) -> list[dict[str, Any]]:
        """Every kind, with its saved studies (possibly none) and where the notebook writes them."""
        out = []
        for kind, spec in KINDS.items():
            studies = []
            for folder in self._folders(kind):
                study = self._read(kind, folder)
                studies.append({k: study[k] for k in ("study_id", "kind", "status", "reason", "saved_at", "location")}
                               | {"code_commit": (study.get("code") or {}).get("commit") or (study.get("code") or {}).get("git_commit"),
                                  "artifacts": len(study["artifacts"])})
            out.append({"kind": kind, "title": spec["title"], "description": spec["description"],
                        "notebook": spec["notebook"], "folder": f"results/{spec['folder']}/"
                        + (spec.get("folder_glob", "study-*/") if spec["per_study_folders"] else ""), "studies": studies})
        return out

    def _folder(self, kind: str, study_id: str) -> Path | None:
        if kind not in KINDS:
            return None
        for folder in self._folders(kind):
            if KINDS[kind]["per_study_folders"]:
                if folder.name == study_id:
                    return folder
            else:                                        # one folder; its ID is inside the file
                study = self._read(kind, folder)
                if study_id in (study["study_id"], folder.name):
                    return folder
        return None

    def study(self, kind: str, study_id: str) -> dict[str, Any] | None:
        folder = self._folder(kind, study_id)
        return None if folder is None else self._read(kind, folder)

    def artifact(self, kind: str, study_id: str, path: str) -> tuple[bytes, str] | None | str:
        """(content, media type); None for an unknown study; a reason string when the file can't be served."""
        folder = self._folder(kind, study_id)
        if folder is None:
            return None
        study = self._read(kind, folder)
        allowed = {a["path"] for a in study["artifacts"]}
        if path not in allowed:
            return f"{path} is not a listed artifact of this study"
        file = (folder / path).resolve()
        if not file.is_relative_to(folder.resolve()) or not file.is_file():   # no escape through links
            return f"{path} is missing"
        media = MEDIA.get(file.suffix, "application/octet-stream")
        if media == "image/png":
            return file.read_bytes(), media
        with file.open(encoding="utf-8", newline="") as source:
            text = source.read()
        return _scrub(file, text).encode("utf-8"), media


def _scrub(file: Path, text: str) -> str:
    """Remove the absolute directories a run record names (possibly another machine's) from served files."""
    record = file.parent / "record.json"
    if record.is_file():
        try:
            saved = json.loads(record.read_text(encoding="utf-8"))
            directory = (saved.get("outputs") or {}).get("artifacts", {}).get("directory")
        except (json.JSONDecodeError, AttributeError, UnicodeDecodeError):
            directory = None
        if file.name == "record.json" and directory:
            try:
                return json.dumps(public_record(json.loads(text)), indent=2)
            except json.JSONDecodeError:
                pass
        if directory:
            text = scrub_text(text, directory)
            text = scrub_text(text, directory.replace("\\", "\\\\"))
    return text
