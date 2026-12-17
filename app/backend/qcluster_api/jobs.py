"""Job state outside the record (contract open decision 4) and the worker that runs jobs.

The package's runner is synchronous and writes a record only when a run ends, so the backend
keeps its own table: queued, running (with the stage it knows), completed, failed, lost. The
table is saved to disk after every change. When the server starts, any job still queued or
running belongs to a process that died, so it is reported as ``lost``: never as failed with an
invented reason.

One worker thread runs jobs in submission order. Runs are CPU-bound simulations, and one at a time
keeps PennyLane and scikit-learn free of shared-state surprises; a queued run simply waits.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import queue
import threading
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from quantum_clustering.data import EvaluationLabels, FeatureData, load_wdbc, select_features, select_subset
from quantum_clustering.evaluation import prepare_evaluation_space
from quantum_clustering.full_pca_clustering import fit_full_representation
from quantum_clustering.full_pca_experiment import captured_variance, feature_panel_details, fit_axes, prepare_full_pca
from quantum_clustering.graphs import median_pairwise_distance, pairwise_squared_distances
from quantum_clustering.run_records import feature_identity
from quantum_clustering.kmeans import run_kmeans_experiment
from quantum_clustering.qaoa import run_qaoa_experiment
from quantum_clustering.spectral import run_spectral_experiment

from quantum_clustering.noise import GateNoise
from quantum_clustering.zne import run_zne_diagnostic
from quantum_clustering.zne_source import RECONSTRUCTION_TOLERANCE

from .requests import DiagnosticPlan, RunPlan
from .contract import QUANTUM_PCA_SELECTED_PRESET

FINISHED = ("completed", "failed", "lost")
WRAPPERS = {"kmeans": run_kmeans_experiment, "spectral": run_spectral_experiment, "qaoa": run_qaoa_experiment}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class DatasetSource:
    dataset_id: str
    path: Path
    name: str
    license: str
    documented_sha256: str | None


class Datasets:
    """Prepared datasets the server can load, read once per file version."""

    def __init__(self, sources: list[DatasetSource]) -> None:
        self.sources = {s.dataset_id: s for s in sources}
        self._cache: dict[str, tuple[tuple[int, int], FeatureData, EvaluationLabels, str]] = {}
        self._lock = threading.Lock()

    def load(self, dataset_id: str) -> tuple[FeatureData, EvaluationLabels, str]:
        source = self.sources[dataset_id]
        stat = source.path.stat()
        version = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            cached = self._cache.get(dataset_id)
            if cached is None or cached[0] != version:
                features, labels = load_wdbc(source.path)
                checksum = hashlib.sha256(source.path.read_bytes()).hexdigest()
                cached = (version, features, labels, checksum)
                self._cache[dataset_id] = cached
            return cached[1], cached[2], cached[3]


class JobStore:
    """Jobs, comparisons and idempotency keys, saved as one JSON file after every change."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.data: dict[str, Any] = {"jobs": {}, "comparisons": {}, "idempotency": {}, "removed": {}}
        if path.is_file():
            self.data = json.loads(path.read_text(encoding="utf-8"))
            self.data.setdefault("removed", {})
        lost = False
        for job in self.data["jobs"].values():
            if job["state"] in ("queued", "running"):   # its process is gone and left no record
                # finished_at = when the loss was noticed, so the retention period can start (#77).
                job.update(state="lost", stage=None, finished_at=job.get("finished_at") or now())
                lost = True
        if lost:
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        os.replace(temporary, self.path)                  # atomic: never a half-written table

    def idempotent(self, key: str, body_hash: str) -> dict[str, Any] | None | bool:
        """The stored response for this key; False when the key was used with a different body."""
        with self.lock:
            entry = self.data["idempotency"].get(key)
            if entry is None:
                return None
            return entry["response"] if entry["body_hash"] == body_hash else False

    def reserve(self, key: str, body_hash: str, plan: RunPlan) -> dict[str, Any]:
        """Reserve run IDs and queue every run of one submission; return the 202 body."""
        with self.lock:
            comparison_id = f"cmp-{uuid4().hex}"
            submitted = now()
            for method in plan.methods:
                method.run_id = f"{method.id_prefix}-{uuid4().hex}"
                self.data["jobs"][method.run_id] = {
                    "run_id": method.run_id, "comparison_id": comparison_id, "method": method.method,
                    "noise": method.noise_condition, "representation": method.representation,
                    # QAOA only: which optimizer trained it (null for fixed angles), so runs can be told apart.
                    "optimizer": method.kwargs["optimizer"].method if method.kwargs.get("optimizer") else None,
                    "state": "queued", "stage": None, "submitted_at": submitted,
                    "started_at": None, "finished_at": None, "error": None, "fit_ids": [], **method.job_fields,
                }
            # managed: subject to retention and cleanup (#77); comparisons from before #77 never are.
            self.data["comparisons"][comparison_id] = {"submitted_at": submitted, "managed": True,
                                                       "run_ids": [m.run_id for m in plan.methods],
                                                       "received_at": None, "bundle_sha256": None}
            response = {"comparison_id": comparison_id,
                        "runs": [{"method": m.method, "run_id": m.run_id, "state": "queued"} for m in plan.methods]}
            self.data["idempotency"][key] = {"body_hash": body_hash, "response": response}
            self._save()
            return response

    def update(self, run_id: str, **changes: Any) -> None:
        with self.lock:
            self.data["jobs"][run_id].update(changes)
            self._save()

    def job(self, run_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self.data["jobs"].get(run_id)
            return None if job is None else dict(job)

    def comparison(self, comparison_id: str) -> list[dict[str, Any]] | None:
        with self.lock:
            entry = self.data["comparisons"].get(comparison_id)
            return None if entry is None else [dict(self.data["jobs"][i]) for i in entry["run_ids"]]


class Worker:
    """Runs queued jobs one at a time through the package's own ``run_*_experiment`` wrappers."""

    def __init__(self, store: JobStore, datasets: Datasets, *, project_root: Path, results_dir: Path) -> None:
        self.store, self.datasets = store, datasets
        self.project_root, self.results_dir = project_root, results_dir
        self.queue: queue.Queue[tuple[RunPlan, int] | None] = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name="qcluster-worker", daemon=True)
        self.thread.start()

    def submit(self, plan: RunPlan) -> None:
        for index in range(len(plan.methods)):
            self.queue.put((plan, index))

    def wait_idle(self, timeout: float = 120.0) -> bool:
        """For tests and shutdown: block until every queued job has finished."""
        done = threading.Event()
        threading.Thread(target=lambda: (self.queue.join(), done.set()), daemon=True).start()
        return done.wait(timeout)

    def stop(self) -> None:
        self.queue.put(None)

    def _loop(self) -> None:
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                self.run(*item)
            finally:
                self.queue.task_done()

    def _representation(self, plan: RunPlan, run_id: str, selected: FeatureData,
                        branch: str = "quantum") -> tuple[dict, FeatureData]:
        """A submission's full-population PCA fit (#71, #78): made once per branch on all rows, then reused.

        ``branch`` is "quantum" (measured, the preset's budget) or, in a comparison, "classical": the
        same z-score transform of the same rows and features, the same retained dimension. A failed or
        unresolved measured fit fails its runs; classical PCA never stands in for it.
        """
        fits = plan.shared.setdefault("fits", {})
        if branch not in fits:
            if "scaled_fit" not in plan.shared:
                scaled, scaler, seconds = prepare_full_pca(selected, plan.quantum_pca["scaling"])
                plan.shared["scaled_fit"] = scaled, scaler, seconds, feature_identity(scaled)
            scaled, scaler, scaling_seconds, identity = plan.shared["scaled_fit"]
            self.store.update(run_id, stage="representation_fit")
            settings = {k: plan.quantum_pca[k] for k in ("phase_bits", "discovery_shots", "tomography_shots_per_basis")}
            if branch == "quantum":
                fit, projection = fit_full_representation(scaled, plan.pca_components, settings, plan.quantum_pca["seed"])
            else:
                fit, projection = fit_full_representation(scaled, plan.pca_components)
            axes = fit_axes(fit)
            record = {**fit, "kind": "api_representation_fit", "schema_version": 1, "preset": plan.quantum_pca["preset"],
                      "comparison_run_ids": [m.run_id for m in plan.methods],
                      "fit_population": {"n_samples": len(scaled.sample_ids), "feature_names": list(scaled.feature_names),
                                         "scaling": plan.quantum_pca["scaling"], "labels_used": False},
                      "fit_input": identity,
                      "settings": {**settings, "seed": plan.quantum_pca["seed"]} if branch == "quantum" else {"method": "covariance_eigenvectors"},
                      "captured_variance": None if axes is None or fit["status"] != "completed" else captured_variance(scaled, axes),
                      "paired": plan.compare,
                      "timing": {**fit["timing"], "shared_scaling_seconds": scaling_seconds},
                      "created_at": now()}
            if branch == "quantum" and plan.quantum_pca["preset"] == QUANTUM_PCA_SELECTED_PRESET:
                record["feature_panel"] = feature_panel_details(scaler, settings)
            folder = self.results_dir / "fits"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{fit['representation_id']}.json").write_text(json.dumps(record, indent=1, allow_nan=False), encoding="utf-8")
            fits[branch] = (record, projection)
        fit, projection = fits[branch]
        self.store.update(run_id, fit_ids=[fit["representation_id"]])       # cleanup keeps it while in use (#77)
        if fit["status"] != "completed" or projection is None:
            label = "quantum-assisted PCA" if branch == "quantum" else "classical PCA"
            raise RuntimeError(f"{label} {fit['status']}: {fit['reason']} (fit {fit['representation_id']}; "
                               + ("no classical fallback)" if branch == "quantum" else "no substitute)"))
        return fit, projection

    def run_diagnostic(self, plan: DiagnosticPlan) -> None:
        """#83: the frozen-parameter ZNE diagnostic. Writes its own record; the source run is never modified."""
        method = plan.methods[0]
        diagnostic_id = method.run_id
        self.store.update(diagnostic_id, state="running", stage="reconstruction", started_at=now())
        try:
            source = plan.source
            self.store.update(diagnostic_id, stage="simulation")
            record = run_zne_diagnostic(source.graph, source.parameters, p=source.p, penalty=source.penalty,
                                        gate_noise=GateNoise(**plan.gate_noise), config=plan.config, dataset=source.dataset,
                                        project_root=self.project_root, parameter_source=source.provenance)
            self.store.update(diagnostic_id, stage="record")
            rebuilt = record["outputs"]["exact_ideal_expectation"]
            check = {"source_ideal_expectation": source.ideal_expectation, "rebuilt_ideal_expectation": rebuilt,
                     "tolerance": RECONSTRUCTION_TOLERANCE, "checked": source.ideal_expectation is not None}
            check["absolute_difference"] = (abs(rebuilt - source.ideal_expectation)
                                            if check["checked"] and rebuilt is not None else None)
            check["passed"] = (None if not check["checked"] else
                               check["absolute_difference"] is not None and check["absolute_difference"] <= RECONSTRUCTION_TOLERANCE)
            record.update(run_id=diagnostic_id, diagnostic_id=diagnostic_id, source_run_id=source.provenance["run_id"],
                          comparison_id=self.store.job(diagnostic_id)["comparison_id"],
                          kind="qaoa_zne_diagnostic", reconstruction_check=check, feasibility=plan.feasibility,
                          noise_model={"gate": plan.gate_noise, "readout": None, "source": "configs/noise_experiments.json"})
            if check["passed"] is False:
                record.update(status="failed", failure_reason=(
                    f"reconstruction mismatch: the rebuilt circuit's exact ideal cost {rebuilt} differs from the source's "
                    f"{source.ideal_expectation}; estimates are not reported against it"))
            folder = self.results_dir / diagnostic_id
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "diagnostic.json").write_text(json.dumps(record, indent=1, allow_nan=False), encoding="utf-8")
            failed = record["status"] == "failed"
            self.store.update(diagnostic_id, state="failed" if failed else "completed", stage=None, finished_at=now(),
                              error=record["failure_reason"] if failed else None)
        except Exception as exc:  # noqa: BLE001 - never leave a diagnostic running
            self.store.update(diagnostic_id, state="failed", stage=None, finished_at=now(), error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()

    def run(self, plan: RunPlan, index: int) -> None:
        if isinstance(plan, DiagnosticPlan):
            self.run_diagnostic(plan)
            return
        method = plan.methods[index]
        run_id = method.run_id
        self.store.update(run_id, state="running", stage="subset", started_at=now())
        try:
            features, labels, checksum = self.datasets.load(plan.dataset_id)
            if checksum != plan.shared.get("dataset_sha256", checksum):
                raise ValueError("The dataset changed after submission. Submit the experiment again.")
            selected_preset = plan.quantum_pca and plan.quantum_pca["preset"] == QUANTUM_PCA_SELECTED_PRESET
            if "selected" not in plan.shared:
                selected = select_features(features, plan.features)
                if selected is features and not selected_preset:
                    # Preserve the legacy column layout so scaling and seeded PCA match earlier runs.
                    selected = FeatureData(features.sample_ids, features.feature_names, np.asfortranarray(features.X))
                plan.shared["selected"] = selected
            selected = plan.shared["selected"]
            fit = None
            branch = method.representation or "quantum"
            if plan.quantum_pca:
                with plan.shared.setdefault("lock", threading.Lock()):
                    fit, projection = self._representation(plan, run_id, selected, branch)
                self.store.update(run_id, stage="subset", fit_ids=[fit["representation_id"]])
            subset = select_subset(selected, plan.n_samples, plan.subset_seed)     # label-free
            self.store.update(run_id, stage="evaluation_space")
            kwargs = method.kwargs
            graph = kwargs.get("graph_config")
            shared_bandwidth = plan.compare and graph is not None and graph.sigma == "median_pairwise_distance"
            if (plan.metrics or shared_bandwidth) and "scoring_space" not in plan.shared:
                # Named measured PCA follows Phase 7. Ordinary classical runs keep their existing scoring space.
                original = features if selected_preset else selected
                evaluation_rows = subset if original is selected else select_subset(original, plan.n_samples, plan.subset_seed)
                plan.shared["scoring_space"] = prepare_evaluation_space(original, evaluation_features=evaluation_rows)
            space = plan.shared.get("scoring_space")
            dataset = {"id": plan.dataset_id, "sha256": checksum,
                       "selection": {"method": "select_subset", "n_samples": plan.n_samples, "seed": plan.subset_seed,
                                     "labels_used": False}}
            if len(plan.features) != len(features.feature_names):
                dataset["features"] = list(plan.features)
            self.store.update(run_id, stage=method.method)
            inputs, scaling, components, metadata = subset, plan.scaling, plan.pca_components, None
            sigma = None
            if shared_bandwidth:
                if "sigma" not in plan.shared:
                    plan.shared["sigma"] = median_pairwise_distance(pairwise_squared_distances(space.features.X))
                sigma = plan.shared["sigma"]
                kwargs = {**kwargs, "graph_config": dataclasses.replace(graph, sigma=sigma)}
            if fit is not None:
                # Cluster the subset's rows of the full-population scores; nothing is refitted (#71).
                rows = {sample_id: i for i, sample_id in enumerate(projection.sample_ids)}
                inputs = FeatureData(subset.sample_ids, projection.feature_names,
                                     projection.X[[rows[i] for i in subset.sample_ids]])
                scaling, components = None, None
                metadata = {"pca_source_id": fit["representation_id"], "pca_branch": fit["branch"],
                            "quantum_pca_seed": fit["quantum_seed"], "preset": fit["preset"],
                            "fit_population": {"n_samples": fit["fit_population"]["n_samples"], "labels_used": False},
                            "feature_order": fit["fit_population"]["feature_names"],
                            "fit_input_sha256": fit["fit_input"]["input_sha256"],
                            "representation_reused": any(m.representation == method.representation for m in plan.methods[:index]),
                            "fit_cost_accounted_in": f"fits/{fit['representation_id']}.json"}
                if selected_preset:
                    metadata["evaluation_policy"] = "full_original_zscore"
                if plan.compare:
                    metadata.update(paired_representation=True, bandwidth_policy="shared_scaled_original_subset_median"
                                    if sigma is not None else "request", graph_sigma=sigma)
            record = WRAPPERS[method.method](
                inputs, dataset=dataset, scaling=scaling, pca_components=components,
                representation_metadata=metadata,
                evaluation_space=space if plan.metrics else None, evaluation_labels=labels if "ari" in plan.metrics else None,
                project_root=self.project_root, output_dir=self.results_dir, run_id=run_id, **kwargs)
            self.store.update(run_id, state=record["status"], stage=None, finished_at=now())
        except Exception as exc:  # noqa: BLE001 - any error must end the job visibly, never leave it running
            # The wrappers record solver failures themselves; reaching here means no record was written.
            self.store.update(run_id, state="failed", stage=None, finished_at=now(),
                              error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
