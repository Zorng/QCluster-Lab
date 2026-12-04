"""FastAPI routes for docs/application_contract.md (Issue #39): a thin layer over the package.

Run it from the repository root (see app/backend/README.md):

    .venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8000
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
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
from .requests import ApiError, SubmitRequest, plan_runs, refuse_study_only
from .studies import KINDS as STUDY_KINDS, Studies

RUN_ID = re.compile(r"^run-[0-9a-f]{32}$")              # anything else can never name a file
COMPARISON_ID = re.compile(r"^cmp-[0-9a-f]{32}$")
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

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root)
        if self.results_dir is None:
            self.results_dir = Path(os.environ.get("QCLUSTER_RESULTS_DIR", self.project_root / "results" / "api"))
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
    store = JobStore(results_dir / "_api" / "jobs.json")
    worker = Worker(store, datasets, project_root=settings.project_root, results_dir=results_dir)
    noise_models = contract.noise_settings(settings.project_root)
    studies = Studies(Path(settings.studies_dir))
    quantum_preset = contract.quantum_pca_preset(settings.project_root)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        worker.stop()                                  # queued jobs left now are reported lost next start

    app = FastAPI(title="QCluster Lab API", version="1", docs_url="/api/docs", openapi_url="/api/openapi.json",
                  lifespan=lifespan)
    app.state.store, app.state.worker, app.state.settings = store, worker, settings
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "Idempotency-Key"])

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
        return {k: job.get(k) for k in ("run_id", "comparison_id", "method", "noise", "optimizer", "state", "stage",
                                        "submitted_at", "started_at", "finished_at", "error")}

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
        if previous is not None:
            return JSONResponse(previous, status_code=202)          # a retry: same runs, nothing new started
        refuse_study_only(body)                      # a capability answer comes before any data question
        dataset_source(body.dataset_id)
        try:
            features, _, _ = datasets.load(body.dataset_id)
        except (OSError, ValueError) as exc:
            raise ApiError(422, "dataset_invalid", f"Dataset {body.dataset_id} cannot be loaded: {exc}",
                           field="dataset_id") from exc
        plan = plan_runs(body, dataset_features=list(features.feature_names), n_rows=len(features.sample_ids),
                         noise_models=noise_models, quantum_pca_preset=quantum_preset)
        response = store.reserve(idempotency_key, body_hash, plan)
        worker.submit(plan)
        return JSONResponse(response, status_code=202)

    @app.get("/api/v1/comparisons/{comparison_id}")
    def get_comparison(comparison_id: str) -> dict[str, Any]:
        jobs = store.comparison(comparison_id) if COMPARISON_ID.match(comparison_id) else None
        if jobs is None:
            raise ApiError(404, "comparison_not_found", f"No comparison {comparison_id}.")
        return {"comparison_id": comparison_id, "runs": [status_of(job) for job in jobs]}

    @app.get("/api/v1/runs/{run_id}/status")
    def get_status(run_id: str) -> dict[str, Any]:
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
        return contract.envelope(record, job["comparison_id"] if job else None, fit)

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
