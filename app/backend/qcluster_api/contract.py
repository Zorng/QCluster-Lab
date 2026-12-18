"""Response shapes of docs/application_contract.md, built from the Python package's own output.

Shared by the live API and by ``app/frontend/scripts/export_fixtures.py``, so fixture mode (#25)
and the backend (#39) produce the same shapes by construction. Nothing here clusters, scores or
records: it reads what the package returns and reshapes it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from quantum_clustering.data import FEATURE_NAMES, EvaluationLabels, FeatureData, load_wdbc
from quantum_clustering.noise import MAX_GATE_NOISE_QUBITS
from quantum_clustering.objective import EXACT_MAX_VERTICES
from quantum_clustering.pca import fit_pca
from quantum_clustering.run_records import method_of

API_PREFIX = "/api/v1"
# Implemented as notebook studies, not as operations the API can run (#65).
STUDY_ONLY = {
    "zne": ("ZNE is not a clustering method: run it as a diagnostic of a completed QAOA run with "
            "POST /diagnostics/zne (#83). Notebook 21's study stays under Saved studies."),
}
EXPORT_FILES = ("record.json", "record.csv", "summary.csv", "input_features.csv")
OPTIMIZERS = ("cobyla", "spsa", "adam")
REFERENCE_COLUMN = "diagnosis"


def noise_settings(project_root: Path) -> dict[str, Any]:
    """The server's declared noise models (#49). Clients choose which to use, never the values."""
    settings = json.loads((project_root / "configs/noise_experiments.json").read_text(encoding="utf-8"))
    return {"gate": settings["gate_noise"], "readout_wires": settings["readout_noise"]["wires"],
            "readout_source": settings["readout_noise"]["source"], "max_gate_noise_qubits": MAX_GATE_NOISE_QUBITS}


QUANTUM_PCA_PRESET = "wdbc_full_feature_v1"


QUANTUM_PCA_SELECTED_PRESET = "wdbc_selected_features_v1"


def quantum_pca_preset(project_root: Path) -> dict[str, Any]:
    """The one live quantum-assisted PCA preset (#71). Budgets come from the team's config, never the client."""
    config = json.loads((project_root / "configs/full_feature_pca.json").read_text(encoding="utf-8"))
    return {"preset": QUANTUM_PCA_PRESET, "dataset": "wdbc", "scaling": config["scaling"],
            "components": list(config["components"]), "phase_bits": config["phase_bits"],
            "discovery_shots": config["discovery_shots"], "tomography_shots_per_basis": config["tomography_shots_per_basis"],
            "tomography_settings": 243, "fit_population": "all_rows_all_features"}


def zne_capability(project_root: Path) -> dict[str, Any]:
    """#83: the live frozen-parameter ZNE diagnostic and its server-side limits."""
    from quantum_clustering.zne_source import preset

    settings = preset(project_root)
    return {"area": "execution", "id": "zne", "status": "supported",
            "reason": "Frozen-parameter ZNE of a completed QAOA run's expected cost (gate noise only; scales 1, 3, 5; "
                      "linear extrapolation). A diagnostic, not a new clustering.",
            "limits": {"n_samples": {"min": 2, "max": settings["max_qubits"]},
                       "max_gates_per_circuit": settings["max_gates_per_circuit"],
                       "repeats": {"min": 1, "max": len(settings["seeds"]), "default": len(settings["seeds"])},
                       "total_shots_per_repeat": settings["total_shots"], "scales": settings["scales"]}}


def capabilities(project_root: Path, *, max_samples: int = 569) -> dict[str, Any]:
    from .studies import KINDS as STUDY_KINDS          # studies.py imports this module

    noise = noise_settings(project_root)
    qpca = quantum_pca_preset(project_root)
    planned = lambda area, id_, reason: {"area": area, "id": id_, "status": "planned", "reason": reason}  # noqa: E731
    return {
        "api_version": 1,
        "execution": {"mode": "simulation", "hardware": False, "device": "default.qubit"},
        "options": [
            {"area": "dataset", "id": "wdbc", "status": "supported"},
            planned("dataset", "csv_upload", "No general CSV loader exists; only the WDBC format is read"),
            {"area": "preprocessing", "id": "zscore", "status": "supported"},
            {"area": "preprocessing", "id": "range", "status": "supported"},
            {"area": "preprocessing", "id": "classical_pca", "status": "supported"},
            {"area": "preprocessing", "id": "quantum_pca", "status": "supported",
             "reason": (f"Measured (quantum-assisted) PCA, simulated: fitted on all WDBC samples and 30 features (z-score), "
                        f"k = {' or '.join(map(str, qpca['components']))}; the selected subset is clustered. "
                        f"Fixed budget: {qpca['phase_bits']} phase bits, {qpca['discovery_shots']:,} discovery shots, "
                        f"{qpca['tomography_shots_per_basis']:,} shots × {qpca['tomography_settings']} tomography settings."),
             "preset": qpca,
             "limits": {"pca_components": {"allowed": qpca["components"]}, "features": {"all": len(FEATURE_NAMES)}}},
            {"area": "preprocessing", "id": "quantum_pca_selected", "status": "supported",
             "reason": "Fits selected WDBC columns on all rows. Silhouette uses all 30 scaled original features.",
             "preset": {**qpca, "preset": QUANTUM_PCA_SELECTED_PRESET, "components": list(range(1, max(qpca["components"]) + 1)),
                        "tomography_settings": None, "fit_population": "all_rows_selected_features"},
             "limits": {"features": {"min": 2, "max": len(FEATURE_NAMES)},
                        "pca_components": {"min": 1, "max": max(qpca["components"])}}},
            {"area": "method", "id": "kmeans", "status": "supported"},
            {"area": "method", "id": "spectral", "status": "supported"},
            {"area": "method", "id": "qaoa", "status": "supported",
             "limits": {"n_samples": {"min": 2, "max": EXACT_MAX_VERTICES}, "p": {"min": 1},
                        "final_shots": {"min": 1}, "optimization_shots": {"min": 0}},
             "optimizers": list(OPTIMIZERS)},
            {"area": "graph", "id": "full_rbf", "status": "supported"},
            {"area": "graph", "id": "knn_rbf", "status": "supported"},
            {"area": "metric", "id": "silhouette", "status": "supported"},
            {"area": "metric", "id": "ari", "status": "supported"},
            planned("metric", "davies_bouldin", "Deferred in Issue #22"),
            {"area": "execution", "id": "gate_noise", "status": "supported",
             "limits": {"n_samples": {"min": 2, "max": noise["max_gate_noise_qubits"]}},
             "reason": (f"Synthetic depolarizing rates {noise['gate']['after_one_qubit']} after one-qubit gates and "
                        f"{noise['gate']['per_wire_after_two_qubit']} per wire after two-qubit gates; frozen angles only")},
            {"area": "execution", "id": "readout_noise", "status": "supported",
             "limits": {"n_samples": {"min": 2, "max": len(noise["readout_wires"])}},
             "reason": ("Assignment errors from the IBM ibm_boston calibration screenshot (one row per wire); "
                        "applies to training and final sampling, so angles may be frozen or optimized")},
            zne_capability(project_root),
            planned("execution", "hardware", "No hardware backend"),
            planned("mode", "classification", "A later, separate mode"),
            # Saved notebook studies: readable through /studies, never executed by the API (#65).
            *({"area": "study", "id": kind, "status": "saved_results", "reason": spec["description"],
               "notebook": spec["notebook"], "folder": f"results/{spec['folder']}/"} for kind, spec in STUDY_KINDS.items()),
        ],
        "missing_data_policy": "reject",
        "n_clusters": [2],
        "limits": {"n_samples": {"min": 2, "max": max_samples}},
    }


def constant_feature_names(features: FeatureData) -> list[str]:
    x = features.X
    return [name for name, low, high in zip(features.feature_names, x.min(axis=0), x.max(axis=0), strict=True)
            if low == high]


def validation_from_data(dataset_id: str, features: FeatureData, labels: EvaluationLabels, *,
                         name: str, license_: str, checksum: str | None, documented: str | None) -> dict[str, Any]:
    """A passed validation: schema, reference column (evaluation only) and data checks."""
    x = features.X
    counts = {c: labels.diagnosis.count(c) for c in sorted(set(labels.diagnosis))}
    return {
        "dataset_id": dataset_id, "valid": True,
        "source": {"name": name, "license": license_, "sha256": checksum,
                   "checksum_matches_documented": checksum is not None and checksum == documented},
        "n_rows": len(features.sample_ids),
        "id_field": "first field: original sample ID, kept as a string",
        "features": [{"name": n, "group": n.split("_", 1)[0]} for n in features.feature_names],
        "reference": {"name": REFERENCE_COLUMN, "role": "evaluation_only", "counts": counts},
        "checks": {"unique_ids": len(set(features.sample_ids)) == len(features.sample_ids),
                   "missing_values": int(np.isnan(x).sum()), "nonfinite_values": int((~np.isfinite(x)).sum()),
                   "duplicate_feature_rows": int(len(x) - len(np.unique(x, axis=0))),
                   "zero_variance_features": constant_feature_names(features)},
        "problems": [],
    }


_ROW = re.compile(r"^Row (\d+): (.*)$")
_CODES = {"missing or nonnumeric feature": "missing_value", "nonfinite feature": "nonfinite_value",
          "invalid sample ID": "invalid_id", "invalid diagnosis label": "invalid_reference_label"}


def failed_validation(dataset_id: str, message: str, *, name: str, license_: str, checksum: str | None) -> dict[str, Any]:
    """The loader's own error as a problem row. The loader stops at the first problem, so one is listed."""
    match = _ROW.match(message)
    detail = match.group(2) if match else message
    code = next((c for prefix, c in _CODES.items() if detail.startswith(prefix)),
                "duplicate_id" if detail.startswith("duplicate sample ID") else
                "wrong_field_count" if detail.startswith("expected 32 fields") else "invalid_file")
    suffix = " Missing values are rejected; there is no imputation." if code == "missing_value" else ""
    return {"dataset_id": dataset_id, "valid": False,
            "source": {"name": name, "license": license_, "sha256": checksum, "checksum_matches_documented": False},
            "n_rows": None, "id_field": None, "features": [], "reference": None, "checks": None,
            "problems": [{"row": int(match.group(1)) if match else None, "column": None, "code": code,
                          "message": message.rstrip(".") + "." + suffix}]}


def validate_wdbc_file(dataset_id: str, path: Path, *, name: str, license_: str, checksum: str | None,
                       documented: str | None) -> dict[str, Any]:
    if not path.is_file():
        return {"dataset_id": dataset_id, "valid": False,
                "source": {"name": name, "license": license_, "sha256": None, "checksum_matches_documented": False},
                "n_rows": None, "id_field": None, "features": [], "reference": None, "checks": None,
                "problems": [{"row": None, "column": None, "code": "file_not_found",
                              "message": "Prepared dataset not found on the server. Download it as described in data/README.md."}]}
    try:
        features, labels = load_wdbc(path)
    except ValueError as exc:
        return failed_validation(dataset_id, str(exc), name=name, license_=license_, checksum=checksum)
    return validation_from_data(dataset_id, features, labels, name=name, license_=license_,
                                checksum=checksum, documented=documented)


def projection(record: dict[str, Any]) -> dict[str, Any]:
    """Contract open decision 3: PCA-2 of the shared evaluation space, labelled as display only."""
    evaluation = record["outputs"].get("evaluation") or {}
    x = evaluation.get("X")
    if x is None:
        return {"available": False, "reason": "no shared evaluation space in this record"}
    space = FeatureData(tuple(evaluation["sample_ids"]), tuple(evaluation["feature_names"]), np.asarray(x, dtype=float))
    if len(space.sample_ids) < 3:
        return {"available": False, "reason": "fewer than three samples"}
    coords = fit_pca(space, 2).transform(space).X      # the package's own PCA, with its checks
    coords = coords * np.where(coords.sum(axis=0) < 0, -1, 1)   # fixed sign, for display only
    return {"available": True, "method": "pca_2_of_shared_evaluation_space",
            "label": "Display projection: PCA-2 of the scaled evaluation space. Not the clustering representation.",
            "sample_ids": evaluation["sample_ids"], "coordinates": np.round(coords, 6).tolist()}


def scrub_text(text: str, directory: str | None) -> str:
    """Remove an absolute server directory, raw or JSON-escaped, from an exported file."""
    if not directory:
        return text
    return text.replace(json.dumps(directory)[1:-1], "").replace(directory, "")


def public_record(record: dict[str, Any]) -> dict[str, Any]:
    """The unchanged v1 record, minus the absolute artifact directory (never exposed)."""
    record = json.loads(json.dumps(record))
    record["outputs"].get("artifacts", {}).pop("directory", None)
    return record


FIT_EXPORT = "representation_fit.json"
FIT_ID = re.compile(r"^pca-[0-9a-f]{32}$")


def fit_source(record: dict[str, Any]) -> str | None:
    """The representation fit a run reused (#71), from its own record; None for runs that fitted their own."""
    metadata = ((record.get("configuration") or {}).get("representation") or {}).get("input_metadata") or {}
    source = metadata.get("pca_source_id")
    return source if isinstance(source, str) and FIT_ID.match(source) else None


def is_paired(record: dict[str, Any]) -> bool:
    """A run of a classical-versus-quantum PCA comparison (#78), from its own record."""
    metadata = ((record.get("configuration") or {}).get("representation") or {}).get("input_metadata") or {}
    return bool(metadata.get("paired_representation"))


def fit_summary(fit: dict[str, Any] | None, source: str) -> dict[str, Any]:
    """What a results view needs from a fit record; its cost is charged here, never inside a run."""
    if fit is None:
        return {"available": False, "representation_id": source, "reason": "the fit record is missing on this server"}
    population = fit.get("fit_population") or {}
    return {"available": True, "representation_id": fit.get("representation_id"), "branch": fit.get("branch"),
            "status": fit.get("status"), "reason": fit.get("reason"), "components": fit.get("components"),
            "quantum_seed": fit.get("quantum_seed"), "preset": fit.get("preset"),
            "fit_population": {"n_samples": population.get("n_samples"), "n_features": len(population.get("feature_names") or []),
                               "scaling": population.get("scaling"), "labels_used": population.get("labels_used")},
            "feature_order": population.get("feature_names"), "settings": fit.get("settings"),
            **({"feature_panel": fit["feature_panel"]} if "feature_panel" in fit else {}),
            "resources": fit.get("resources"), "timing": fit.get("timing"),
            "fit_input_sha256": (fit.get("fit_input") or {}).get("input_sha256"), "created_at": fit.get("created_at"),
            "captured_variance": fit.get("captured_variance"), "paired": bool(fit.get("paired"))}


def representation_comparison(classical: dict[str, Any] | None, quantum: dict[str, Any] | None,
                              ids: dict[str, str | None]) -> dict[str, Any]:
    """#78: the two fits of one paired submission side by side, with a basis-invariant agreement.

    Each fit's cost is charged once, here, never inside a run. A missing or failed fit is reported with
    its reason; nothing is filled in from the other branch.
    """
    from quantum_clustering.full_pca_experiment import fit_axes, subspace_agreement

    branches = {}
    for branch, fit in (("classical", classical), ("quantum", quantum)):
        branches[branch] = fit_summary(fit, ids[branch]) if ids[branch] else {
            "available": False, "representation_id": None, "reason": "no fit was made for this branch"}
    agreement, reason = None, None
    if classical is None or quantum is None:
        reason = "a fit record is missing"
    elif classical.get("status") != "completed" or quantum.get("status") != "completed":
        failed = [b for b, f in (("classical", classical), ("quantum", quantum)) if f.get("status") != "completed"]
        reason = f"no agreement: the {' and '.join(failed)} fit did not complete"
    elif (classical.get("fit_input") or {}).get("input_sha256") != (quantum.get("fit_input") or {}).get("input_sha256"):
        reason = "the two fits were made on different scaled inputs; they are not comparable"
    else:
        agreement = subspace_agreement(fit_axes(classical), fit_axes(quantum))
    population = (classical or quantum or {}).get("fit_population") or {}
    return {"available": agreement is not None, "reason": reason, "agreement": agreement, "branches": branches,
            "population": {"n_samples": population.get("n_samples"), "n_features": len(population.get("feature_names") or []),
                           "scaling": population.get("scaling"), "labels_used": population.get("labels_used")},
            "same_fit_input": None if classical is None or quantum is None else
            (classical.get("fit_input") or {}).get("input_sha256") == (quantum.get("fit_input") or {}).get("input_sha256")}


def envelope(record: dict[str, Any], comparison_id: str | None, representation_fit: dict[str, Any] | None = None,
             paired: dict[str, Any] | None = None) -> dict[str, Any]:
    run_id = record["run_id"]
    links = {name: f"{API_PREFIX}/runs/{run_id}/exports/{name}" for name in EXPORT_FILES}
    out = {"run_id": run_id, "comparison_id": comparison_id, "method": method_of(record),
           "state": record["status"], "links": links,
           "display_projection": projection(record), "record": public_record(record)}
    if representation_fit is not None:
        out["representation_fit"] = representation_fit
        links[FIT_EXPORT] = f"{API_PREFIX}/runs/{run_id}/exports/{FIT_EXPORT}"
    if paired is not None:
        out["representation_comparison"] = paired
    return out
