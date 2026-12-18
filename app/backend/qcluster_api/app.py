"""FastAPI routes for docs/application_contract.md (Issue #39): a thin layer over the package.

Run it from the repository root (see app/backend/README.md):

    .venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8000
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from quantum_clustering.run_records import summary_rows, validate_run_record

from . import contract
from .jobs import Datasets, DatasetSource, JobStore, Worker
from .retention import Credentials, Janitor, Retention, build_bundle, digest, serialize
from quantum_clustering.zne_source import SourceError, check_feasibility, config_for, frozen_source

from .requests import ApiError, DiagnosticPlan, MethodPlan, SubmitRequest, ZneRequest, plan_runs, refuse_study_only
from .studies import KINDS as STUDY_KINDS, Studies

RUN_ID = re.compile(r"^run-[0-9a-f]{32}$")              # anything else can never name a file
COMPARISON_ID = re.compile(r"^cmp-[0-9a-f]{32}$")
DIAGNOSTIC_ID = re.compile(r"^zne-[0-9a-f]{32}$")
MEDIA = {"record.json": "application/json", "record.csv": "text/csv", "summary.csv": "text/csv",
         "input_features.csv": "text/csv"}


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass
class Settings:
    """Where the server reads data and writes runs. Environment variables override the defaults."""

    project_root: Path = field(default_factory=lambda: Path(os.environ.get("QCLUSTER_PROJECT_ROOT", _root())))
    results_dir: Path | None = None
    studies_dir: Path | None = None
    datasets: list[DatasetSource] | None = None
    cors_origins: list[str] = field(default_factory=lambda: os.environ.get(
        "QCLUSTER_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","))
    # Temporary application storage (#77): kept until the browser confirms receipt, or for this long.
    retention_hours: float = field(default_factory=lambda: float(os.environ.get("QCLUSTER_RETENTION_HOURS", "168")))
    tombstone_days: float = field(default_factory=lambda: float(os.environ.get("QCLUSTER_TOMBSTONE_DAYS", "30")))
    # Deletion is off until the browser save-and-receipt flow is validated where the server runs.
    cleanup_enabled: bool = field(default_factory=lambda: os.environ.get("QCLUSTER_CLEANUP", "").lower() in ("1", "true", "on"))
    cleanup_interval_seconds: float = field(default_factory=lambda: float(os.environ.get("QCLUSTER_CLEANUP_INTERVAL_SECONDS", "300")))
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    start_janitor: bool = True
    # Hosting hooks: a deployment can keep the job table elsewhere and run jobs out of process.
    # The defaults are the local JSON file and worker thread.
    store_factory: Callable[[Path], JobStore] = JobStore
    worker_factory: Callable[..., Worker] = Worker
    # Job tokens are derived from this secret; several server instances must share it.
    job_secret: str | None = field(default_factory=lambda: os.environ.get("QCLUSTER_JOB_SECRET") or None)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)
        if self.results_dir is None:
            # A dedicated temporary area (#77); results/api from earlier versions is left as it was.
            self.results_dir = Path(os.environ.get("QCLUSTER_RESULTS_DIR", self.project_root / "results" / "app_runs"))
        if self.studies_dir is None:     # where the notebooks save their studies (read-only for the API)
            self.studies_dir = Path(os.environ.get("QCLUSTER_STUDIES_DIR", self.project_root / "results"))
        if self.datasets is None:
            config = json.loads((self.project_root / "configs/end_to_end_comparison.json").read_text(encoding="utf-8"))
            self.datasets = [DatasetSource(
                "wdbc", Path(os.environ.get("QCLUSTER_WDBC_PATH", self.project_root / config["dataset"]["path"])),
                "WDBC breast cancer (UCI)", "CC BY 4.0", config["dataset"]["sha256"])]


def _error(status: int, code: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse(ApiError(status, code, message, **extra).body(), status_code=status)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    results_dir = Path(settings.results_dir)
    datasets = Datasets(settings.datasets)
    store = settings.store_factory(results_dir / "_api" / "jobs.json")
    worker = settings.worker_factory(store, datasets, project_root=settings.project_root, results_dir=results_dir)
    noise_models = contract.noise_settings(settings.project_root)
    studies = Studies(Path(settings.studies_dir))
    quantum_preset = contract.quantum_pca_preset(settings.project_root)
    credentials = Credentials(results_dir / "_api" / "job_secret", secret=settings.job_secret)
    retention = Retention(store, results_dir, retention=timedelta(hours=settings.retention_hours),
                          tombstone=timedelta(days=settings.tombstone_days), enabled=settings.cleanup_enabled,
                          clock=settings.clock)
    janitor = Janitor(retention, settings.cleanup_interval_seconds)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if settings.start_janitor:
            janitor.start()
        yield
        janitor.stop()
        worker.stop()                                  # queued jobs left now are reported lost next start

    app = FastAPI(title="QCluster Lab API", version="1", docs_url="/api/docs", openapi_url="/api/openapi.json",
                  lifespan=lifespan)
    app.state.store, app.state.worker, app.state.settings = store, worker, settings
    app.state.retention, app.state.credentials = retention, credentials
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "Idempotency-Key", "X-Job-Token"],
                       expose_headers=["X-Bundle-SHA256", "X-Next-Cursor"])

    # ---- errors: always the contract's one shape ------------------------------------------------
    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"] if part != "body")
        return _error(422, "invalid_field", f"{where or 'body'}: {first['msg']}", field=where or None)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "not_found" if exc.status_code == 404 else "http_error", str(exc.detail))

    # ---- helpers ----------------------------------------------------------------------------------
    def record_path(run_id: str) -> Path:
        if not RUN_ID.match(run_id):
            raise ApiError(404, "run_not_found", f"No run {run_id}.")
        return results_dir / run_id / "record.json"

    def load_record(run_id: str) -> dict[str, Any] | None:
        path = record_path(run_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def load_fit(source: str) -> dict[str, Any] | None:
        path = results_dir / "fits" / f"{source}.json"          # source matched pca-<32 hex>: no traversal
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def status_of(job: dict[str, Any]) -> dict[str, Any]:
        return {k: job.get(k) for k in ("run_id", "comparison_id", "method", "noise", "optimizer", "representation", "state",
                                        "stage", "submitted_at", "started_at", "finished_at", "error", "source_run_id")}

    def paired_comparison(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
        """#78: the classical and quantum fits of a paired submission, compared once (None otherwise)."""
        if not any(job.get("representation") for job in jobs):
            return None
        ids: dict[str, str | None] = {"classical": None, "quantum": None}
        for job in jobs:
            branch = job.get("representation")
            if branch in ids and ids[branch] is None and job.get("fit_ids"):
                ids[branch] = job["fit_ids"][0]
        return contract.representation_comparison(*(load_fit(ids[b]) if ids[b] else None for b in ("classical", "quantum")), ids)

    def gone(comparison_id: str, tomb: dict[str, Any], what: str) -> ApiError:
        why = ("the browser confirmed it saved them" if tomb["reason"] == "received"
               else "the retention period ended before a browser confirmed saving them")
        return ApiError(410, "results_removed", f"The server removed {what}: {why} ({tomb['removed_at']}).",
                        details={"comparison_id": comparison_id, "reason": tomb["reason"],
                                 "removed_at": tomb["removed_at"], "received_at": tomb.get("received_at")})

    def check_run(run_id: str) -> None:
        """A run whose outputs were cleaned up answers 410 with why, not 404 (#77)."""
        if RUN_ID.match(run_id) and store.job(run_id) is None:
            removed = retention.removed_run(run_id)
            if removed:
                raise gone(removed[0], removed[1], f"run {run_id}")

    def owned(comparison_id: str, token: str | None) -> list[dict[str, Any]]:
        """The jobs of a submission, for the client holding its job token only."""
        if not COMPARISON_ID.match(comparison_id):
            raise ApiError(404, "comparison_not_found", f"No comparison {comparison_id}.")
        if not credentials.valid(comparison_id, token):
            raise ApiError(403, "job_token_invalid", "Send the X-Job-Token returned when this comparison was submitted.",
                           field="X-Job-Token")
        tomb = retention.removed(comparison_id)
        if tomb is not None:
            raise gone(comparison_id, tomb, f"comparison {comparison_id}")
        jobs = store.comparison(comparison_id)
        if jobs is None:
            raise ApiError(404, "comparison_not_found", f"No comparison {comparison_id}.")
        return jobs

    def load_diagnostic(diagnostic_id: str) -> dict[str, Any] | None:
        path = results_dir / diagnostic_id / "diagnostic.json"           # diagnostic_id matched zne-<32 hex>
        return json.loads(path.read_text(encoding="utf-8")) if DIAGNOSTIC_ID.match(diagnostic_id) and path.is_file() else None

    def bundle_bytes(comparison_id: str, jobs: list[dict[str, Any]]) -> bytes:
        paired = paired_comparison(jobs)

        def wrap(record: dict[str, Any], source: str | None, fit: dict[str, Any] | None) -> dict[str, Any]:
            return contract.envelope(record, comparison_id, None if source is None else contract.fit_summary(fit, source),
                                     paired if paired is not None and contract.is_paired(record) else None)

        def text(run_id: str, name: str, record: dict[str, Any]) -> str | None:
            path = results_dir / run_id / name
            if not path.is_file():
                return None
            with path.open(encoding="utf-8", newline="") as source:
                return contract.scrub_text(source.read(), record["outputs"].get("artifacts", {}).get("directory"))

        with store.lock:                                   # cleanup cannot remove files while they are read
            entry = dict(store.data["comparisons"][comparison_id])
            runs = [job for job in jobs if job["method"] != "zne_diagnostic"]
            diagnostics = [{key: job.get(key) for key in ("run_id", "source_run_id", "state", "error", "submitted_at",
                                                          "started_at", "finished_at")} | {"record": load_diagnostic(job["run_id"])}
                           for job in jobs if job["method"] == "zne_diagnostic"]
            extra: dict[str, Any] = {}
            if paired is not None:
                extra["representation_comparison"] = paired
            if diagnostics:
                extra["diagnostics"] = [{"diagnostic_id": d.pop("run_id"), **d} for d in diagnostics]
            bundle = build_bundle(comparison_id, entry, runs, load_record=load_record, load_fit=load_fit,
                                  envelope=wrap, export_text=text, extra=extra or None)
            if diagnostics:
                bundle["complete"] = bundle["complete"] and all(d["record"] is not None for d in bundle["diagnostics"])
        return serialize(bundle)

    def dataset_source(dataset_id: str) -> DatasetSource:
        source = datasets.sources.get(dataset_id)
        if source is None:
            raise ApiError(404, "dataset_not_found", f"No prepared dataset {dataset_id}.", field="dataset_id")
        return source

    # ---- routes -----------------------------------------------------------------------------------
    @app.get("/api/v1/capabilities")
    def get_capabilities() -> dict[str, Any]:
        return contract.capabilities(settings.project_root)

    @app.get("/api/v1/datasets")
    def get_datasets() -> dict[str, Any]:
        rows = []
        for source in datasets.sources.values():
            try:
                n_rows = len(datasets.load(source.dataset_id)[0].sample_ids)
            except (OSError, ValueError):
                n_rows = None                       # absent or invalid: validation explains why
            rows.append({"dataset_id": source.dataset_id, "name": source.name, "license": source.license, "n_rows": n_rows})
        return {"datasets": rows}

    @app.post("/api/v1/datasets/validate")
    def validate_dataset(body: dict[str, Any]) -> dict[str, Any]:
        dataset_id = body.get("dataset_id")
        if not isinstance(dataset_id, str) or set(body) != {"dataset_id"}:
            raise ApiError(422, "invalid_field", "Send {\"dataset_id\": \"…\"}", field="dataset_id")
        source = dataset_source(dataset_id)
        checksum = hashlib.sha256(source.path.read_bytes()).hexdigest() if source.path.is_file() else None
        return contract.validate_wdbc_file(dataset_id, source.path, name=source.name, license_=source.license,
                                           checksum=checksum, documented=source.documented_sha256)

    @app.post("/api/v1/runs", status_code=202)
    def submit_runs(body: SubmitRequest,
                    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> Any:
        if not idempotency_key or len(idempotency_key) > 200:
            raise ApiError(422, "idempotency_key_required", "Send an Idempotency-Key header (for example a UUID)",
                           field="Idempotency-Key")
        body_hash = hashlib.sha256(body.model_dump_json().encode()).hexdigest()
        previous = store.idempotent(idempotency_key, body_hash)
        if previous is False:
            raise ApiError(409, "idempotency_conflict", "This Idempotency-Key was already used with a different body")
        if previous is not None:                                    # a retry: same runs, nothing new started
            return JSONResponse({**previous, "job_token": credentials.token(previous["comparison_id"])}, status_code=202)
        refuse_study_only(body)                      # a capability answer comes before any data question
        dataset_source(body.dataset_id)
        try:
            features, _, checksum = datasets.load(body.dataset_id)
        except (OSError, ValueError) as exc:
            raise ApiError(422, "dataset_invalid", f"Dataset {body.dataset_id} cannot be loaded: {exc}",
                           field="dataset_id") from exc
        qpca = body.preprocessing.quantum_pca
        constant = contract.constant_feature_names(features) if qpca and qpca.preset == contract.QUANTUM_PCA_SELECTED_PRESET else []
        plan = plan_runs(body, dataset_features=list(features.feature_names), n_rows=len(features.sample_ids),
                         noise_models=noise_models, quantum_pca_preset=quantum_preset, constant_features=constant)
        plan.shared["dataset_sha256"] = checksum
        response = store.reserve(idempotency_key, body_hash, plan)
        worker.submit(plan)
        # The token is derived, never stored: a retry with the same key gets the same one back.
        return JSONResponse({**response, "job_token": credentials.token(response["comparison_id"])}, status_code=202)

    # ---- frozen-parameter ZNE diagnostics (#83) --------------------------------------------------------
    def zne_source(body: ZneRequest):
        """The source run, from this server's files or from the browser's validated bundle. Never a path."""
        origin: dict[str, Any]
        if body.source_bundle is not None:
            data = body.source_bundle.text.encode("utf-8")
            if digest(data) != body.source_bundle.sha256:
                raise ApiError(422, "source_bundle_invalid", "The source bundle does not match its SHA-256; send the "
                               "copy saved in the browser unchanged.", field="source_bundle.sha256")
            try:
                bundle = json.loads(data)
            except ValueError as exc:
                raise ApiError(422, "source_bundle_invalid", "The source bundle is not JSON.", field="source_bundle.text") from exc
            if not isinstance(bundle, dict) or bundle.get("kind") != "qcluster_result_bundle" or bundle.get("bundle_version") != 1:
                raise ApiError(422, "source_bundle_invalid", "The source bundle is not a version 1 result bundle.",
                               field="source_bundle.text")
            run = next((r for r in bundle.get("runs") or [] if isinstance(r, dict) and r.get("run_id") == body.source_run_id), None)
            record = ((run or {}).get("envelope") or {}).get("record")
            if record is None:
                raise ApiError(422, "source_bundle_invalid", f"The bundle holds no record for {body.source_run_id}.",
                               field="source_run_id")
            if record.get("run_id") != body.source_run_id:
                raise ApiError(422, "source_bundle_invalid", "The bundle's record belongs to another run.", field="source_run_id")
            source_dataset = datasets.sources.get((record.get("dataset") or {}).get("id"))
            if source_dataset is None or (record.get("dataset") or {}).get("sha256") != datasets.load(source_dataset.dataset_id)[2]:
                raise ApiError(422, "source_dataset_mismatch", "The bundled run was made on a dataset this server does not "
                               "hold (checksum differs).", field="source_bundle")
            origin = {"kind": "browser_bundle", "bundle_sha256": body.source_bundle.sha256,
                      "comparison_id": bundle.get("comparison_id"), "demonstration": bool(bundle.get("demonstration"))}
        else:
            record = load_record(body.source_run_id)
            if record is None:
                removed = retention.removed_run(body.source_run_id)
                if removed:
                    raise ApiError(410, "source_removed", f"The server no longer holds run {body.source_run_id} "
                                   f"({removed[1]['reason']}); send the bundle saved in the browser as source_bundle.",
                                   field="source_run_id", details={"reason": removed[1]["reason"]})
                raise ApiError(404, "run_not_found", f"No saved run {body.source_run_id}; if your browser saved it, "
                               "send that bundle as source_bundle.", field="source_run_id")
            origin = {"kind": "server_record"}
        try:
            source = frozen_source(record, origin=origin)
            config = config_for(settings.project_root, body.repeats)
            feasibility = check_feasibility(source, config)
        except SourceError as exc:
            raise ApiError(422, exc.code, str(exc), field="source_run_id") from exc
        return source, config, feasibility

    @app.post("/api/v1/diagnostics/zne", status_code=202)
    def submit_zne(body: ZneRequest, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> Any:
        if not idempotency_key or len(idempotency_key) > 200:
            raise ApiError(422, "idempotency_key_required", "Send an Idempotency-Key header (for example a UUID)",
                           field="Idempotency-Key")
        body_hash = hashlib.sha256(("zne:" + body.model_dump_json()).encode()).hexdigest()
        previous = store.idempotent(idempotency_key, body_hash)
        if previous is False:
            raise ApiError(409, "idempotency_conflict", "This Idempotency-Key was already used with a different body")
        if previous is not None:
            return JSONResponse({**previous, "job_token": credentials.token(previous["comparison_id"])}, status_code=202)
        source, config, feasibility = zne_source(body)          # every check before anything is queued
        plan = DiagnosticPlan(source, config, noise_models["gate"], feasibility, methods=[MethodPlan(
            "zne_diagnostic", {}, "gate", id_prefix="zne", job_fields={"source_run_id": body.source_run_id})])
        response = store.reserve(idempotency_key, body_hash, plan)
        response["diagnostic_id"] = plan.methods[0].run_id
        response["source_run_id"] = body.source_run_id
        with store.lock:
            store.data["idempotency"][idempotency_key]["response"] = response
            store._save()
        worker.submit(plan)
        return JSONResponse({**response, "job_token": credentials.token(response["comparison_id"])}, status_code=202)

    @app.get("/api/v1/diagnostics/{diagnostic_id}")
    def get_diagnostic(diagnostic_id: str) -> dict[str, Any]:
        job = store.job(diagnostic_id) if DIAGNOSTIC_ID.match(diagnostic_id) else None
        if job is None:
            removed = retention.removed_run(diagnostic_id) if DIAGNOSTIC_ID.match(diagnostic_id) else None
            if removed:
                raise gone(removed[0], removed[1], f"diagnostic {diagnostic_id}")
            raise ApiError(404, "diagnostic_not_found", f"No diagnostic {diagnostic_id}.")
        return {**status_of(job), "diagnostic_id": diagnostic_id, "source_run_id": job.get("source_run_id"),
                "record": load_diagnostic(diagnostic_id)}

    @app.get("/api/v1/comparisons/{comparison_id}")
    def get_comparison(comparison_id: str) -> dict[str, Any]:
        jobs = store.comparison(comparison_id) if COMPARISON_ID.match(comparison_id) else None
        if jobs is None:
            tomb = retention.removed(comparison_id) if COMPARISON_ID.match(comparison_id) else None
            if tomb is not None:
                raise gone(comparison_id, tomb, f"comparison {comparison_id}")
            raise ApiError(404, "comparison_not_found", f"No comparison {comparison_id}.")
        out: dict[str, Any] = {"comparison_id": comparison_id, "runs": [status_of(job) for job in jobs]}
        paired = paired_comparison(jobs)
        if paired is not None:
            out["representation_comparison"] = paired
        described = retention.describe(comparison_id)
        if described is not None:
            out["retention"] = described
        return out

    @app.get("/api/v1/comparisons/{comparison_id}/bundle")
    def get_bundle(comparison_id: str, x_job_token: str | None = Header(default=None)) -> Response:
        jobs = owned(comparison_id, x_job_token)
        unfinished = [job["run_id"] for job in jobs if job["state"] not in ("completed", "failed", "lost")]
        if unfinished:
            raise ApiError(409, "comparison_not_finished", f"{len(unfinished)} run(s) have not finished yet.",
                           value=len(unfinished))
        data = bundle_bytes(comparison_id, jobs)
        return Response(data, media_type="application/json", headers={
            "X-Bundle-SHA256": digest(data), "Content-Disposition": f'attachment; filename="{comparison_id}-bundle.json"'})

    @app.post("/api/v1/comparisons/{comparison_id}/receipt")
    def post_receipt(comparison_id: str, body: dict[str, Any], x_job_token: str | None = Header(default=None)) -> dict[str, Any]:
        sent = body.get("bundle_sha256")
        if set(body) != {"bundle_sha256"} or not isinstance(sent, str) or not re.fullmatch(r"[0-9a-f]{64}", sent):
            raise ApiError(422, "invalid_field", "Send {\"bundle_sha256\": \"<64 hex digits>\"}", field="bundle_sha256")
        if COMPARISON_ID.match(comparison_id) and credentials.valid(comparison_id, x_job_token):
            tomb = retention.removed(comparison_id)
            if tomb is not None and tomb.get("bundle_sha256") == sent:
                # A retried acknowledgement after cleanup: already confirmed, nothing more to do.
                return {"comparison_id": comparison_id, "received_at": tomb["received_at"], "bundle_sha256": sent,
                        "duplicate": True, "cleanup": {"enabled": retention.enabled, "eligible": True}}
        jobs = owned(comparison_id, x_job_token)
        if any(job["state"] not in ("completed", "failed", "lost") for job in jobs):
            raise ApiError(409, "comparison_not_finished", "Runs are still in progress; nothing can be received yet.")
        expected = digest(bundle_bytes(comparison_id, jobs))
        if sent != expected:
            raise ApiError(409, "bundle_mismatch", "This digest is not the bundle the server holds: download it again "
                           "and save it before acknowledging.", field="bundle_sha256")
        return retention.receive(comparison_id, sent)

    @app.get("/api/v1/runs/{run_id}/status")
    def get_status(run_id: str) -> dict[str, Any]:
        check_run(run_id)
        job = store.job(run_id)
        if job is not None:
            return status_of(job)
        record = load_record(run_id)                  # a saved run from before this job table
        if record is None:
            raise ApiError(404, "run_not_found", f"No run {run_id}.")
        timing = record["timing"]
        return {"run_id": run_id, "comparison_id": None, "method": contract.method_of(record), "noise": None,
                "optimizer": (record["configuration"].get("optimizer") or {}).get("method"),
                "state": record["status"], "stage": None, "submitted_at": None,
                "started_at": timing.get("started_at_utc"), "finished_at": timing.get("finished_at_utc"), "error": None}

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        check_run(run_id)
        record = load_record(run_id)
        job = store.job(run_id)
        if record is None:
            if job is None:
                raise ApiError(404, "run_not_found", f"No run {run_id}.")
            detail = {"queued": "is queued", "running": "is still running", "lost": "was lost: the server stopped "
                      "and no record was saved"}.get(job["state"], f"ended without a record ({job['error']})")
            raise ApiError(404, "run_incomplete", f"Run {run_id} {detail}.")
        source = contract.fit_source(record)
        fit = None if source is None else contract.fit_summary(load_fit(source), source)
        paired = None
        if job is not None and contract.is_paired(record):
            paired = paired_comparison(store.comparison(job["comparison_id"]) or [])
        return contract.envelope(record, job["comparison_id"] if job else None, fit, paired)

    @app.get("/api/v1/runs")
    def list_runs(response: Response, limit: int = Query(50, ge=1, le=500), cursor: str | None = None) -> list[dict[str, Any]]:
        records = []
        for path in results_dir.glob("run-*/record.json"):
            try:
                records.append(validate_run_record(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError):
                continue                               # a broken file is not a run; never crash the list
        records.sort(key=lambda r: (r["timing"].get("started_at_utc") or "", r["run_id"]), reverse=True)
        start = int(cursor) if cursor and cursor.isdigit() else 0
        page = records[start:start + limit]
        if start + limit < len(records):
            response.headers["X-Next-Cursor"] = str(start + limit)
        return summary_rows(page)

    @app.get("/api/v1/runs/{run_id}/exports/{file}")
    def export(run_id: str, file: str) -> Response:
        if file not in (*contract.EXPORT_FILES, contract.FIT_EXPORT):
            raise ApiError(404, "export_not_found", f"Exports are {', '.join(contract.EXPORT_FILES)} (and {contract.FIT_EXPORT} "
                           "for quantum-assisted PCA runs).")
        check_run(run_id)
        record = load_record(run_id)
        if record is None:
            raise ApiError(404, "run_incomplete" if store.job(run_id) else "run_not_found",
                           f"Run {run_id} has no saved record.")
        if file == contract.FIT_EXPORT:
            source = contract.fit_source(record)
            fit = None if source is None else load_fit(source)
            if fit is None:
                raise ApiError(404, "export_not_found", f"Run {run_id} has no representation fit record.")
            return Response(json.dumps(fit, indent=1), media_type="application/json",
                            headers={"Content-Disposition": f'attachment; filename="{run_id}-{file}"'})
        if file == "record.json":
            text = json.dumps(contract.public_record(record), indent=2)
        else:
            path = results_dir / run_id / file
            if not path.is_file():
                raise ApiError(404, "export_not_found", f"Run {run_id} has no {file}.")
            # newline="" keeps the runner's CRLF line endings: the file is served unchanged.
            with path.open(encoding="utf-8", newline="") as source:
                text = source.read()
        text = contract.scrub_text(text, record["outputs"].get("artifacts", {}).get("directory"))
        return Response(text, media_type=MEDIA[file],
                        headers={"Content-Disposition": f'attachment; filename="{run_id}-{file}"'})

    # ---- saved notebook studies (#65): read-only, never executed ------------------------------------
    @app.get("/api/v1/studies")
    def list_studies() -> dict[str, Any]:
        return {"kinds": studies.catalog()}

    @app.get("/api/v1/studies/{kind}/{study_id}")
    def get_study(kind: str, study_id: str) -> dict[str, Any]:
        study = studies.study(kind, study_id) if kind in STUDY_KINDS else None
        if study is None:
            raise ApiError(404, "study_not_found", f"No saved {kind} study {study_id}.")
        return study

    @app.get("/api/v1/studies/{kind}/{study_id}/artifacts/{path:path}")
    def get_study_artifact(kind: str, study_id: str, path: str) -> Response:
        found = studies.artifact(kind, study_id, path) if kind in STUDY_KINDS else None
        if found is None:
            raise ApiError(404, "study_not_found", f"No saved {kind} study {study_id}.")
        if isinstance(found, str):
            raise ApiError(404, "artifact_not_found", found)
        content, media = found
        name = f"{study_id}-{path.replace('/', '_')}"
        disposition = "inline" if media == "image/png" else "attachment"
        return Response(content, media_type=media, headers={"Content-Disposition": f'{disposition}; filename="{name}"'})

    return app
