"""Hugging Face Space entry point: the unchanged FastAPI app plus the built frontend, on one origin.

A Space is one long-running container, so the local server's JSON job table and worker thread work
as they are. Results go to /data (persistent storage, if the Space has it) or else to the container
disk, which is wiped when the Space restarts.
"""

import os
import sys
from pathlib import Path

from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app" / "backend")]

from qcluster_api.app import Settings, create_app  # noqa: E402

persistent = Path("/data")
default_results = persistent / "app_runs" if persistent.is_dir() and os.access(persistent, os.W_OK) else ROOT / "results" / "app_runs"

app = create_app(Settings(
    project_root=ROOT,
    results_dir=Path(os.environ.get("QCLUSTER_RESULTS_DIR", default_results)),
    studies_dir=ROOT / "studies",
))
if os.environ.get("QCLUSTER_SERVE_FRONTEND", "1") != "0":
    # Mounted last, so every /api route above wins; index.html for "/".
    app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
else:
    # Backend only (e.g. Render, with the frontend on a Hugging Face Space): "/" just points at the API.
    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {"service": "QCluster Lab API", "api": "/api/v1", "docs": "/api/docs"}
