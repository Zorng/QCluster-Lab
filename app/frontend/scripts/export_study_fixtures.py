"""Export saved-study fixtures for fixture mode (Issue #65).

Reads the trimmed REAL study exports in app/backend/tests/fixtures/studies (see
app/backend/scripts/make_study_fixtures.py) with the backend's own reader, so fixture mode shows
exactly what the live API returns. Writes:

* src/fixtures/studies.json: catalog and study details for "real" studies and the derived "edge"
  cases (failed fit, missing manifest, malformed manifest);
* src/fixtures/study_artifacts.json (loaded only when a file is opened): every listed artifact up
  to 300 kB, scrubbed exactly as the API serves it; text as text, PNG as base64.

Run from the repository root:

    .venv/bin/python app/frontend/scripts/export_study_fixtures.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app/backend"))

from qcluster_api.studies import Studies  # noqa: E402

SOURCE = ROOT / "app/backend/tests/fixtures/studies"
OUT = ROOT / "app/frontend/src/fixtures"
MAX_BYTES = 300_000


def export(root: Path, artifacts: dict) -> dict:
    studies = Studies(root)
    catalog = studies.catalog()
    details = {}
    for kind in catalog:
        for summary in kind["studies"]:
            key = f"{kind['kind']}/{summary['study_id']}"
            detail = studies.study(kind["kind"], summary["study_id"])
            detail["saved_at"] = None                       # file times of a fixture copy mean nothing
            details[key] = detail
            summary["saved_at"] = None
            files = {}
            for artifact in detail["artifacts"]:
                if not artifact["present"] or (artifact["bytes"] or 0) > MAX_BYTES:
                    continue
                content, media = studies.artifact(kind["kind"], summary["study_id"], artifact["path"])
                files[artifact["path"]] = ({"media": media, "base64": base64.b64encode(content).decode()}
                                           if media == "image/png" else {"media": media, "text": content.decode("utf-8")})
            artifacts[key] = files
    return {"kinds": catalog, "details": details}


def main() -> None:
    artifacts: dict = {}
    real = export(SOURCE / "real", artifacts)
    edge_kinds, edge_details = [], {}
    for name in ("failed_fit", "missing", "malformed"):
        part = export(SOURCE / "edge" / name, artifacts)
        edge_kinds.append(part["kinds"])
        edge_details.update(part["details"])
    edge = {"kinds": [{**kinds[0], "studies": [s for part in edge_kinds for s in part[i]["studies"]]}
                      for i, kinds in enumerate(zip(*edge_kinds))], "details": edge_details}
    (OUT / "studies.json").write_text(json.dumps({"real": real, "edge": edge}, indent=1) + "\n", encoding="utf-8")
    (OUT / "study_artifacts.json").write_text(json.dumps(artifacts, separators=(",", ":")) + "\n", encoding="utf-8")
    sizes = {p.name: f"{p.stat().st_size / 1e3:.0f} kB" for p in (OUT / "studies.json", OUT / "study_artifacts.json")}
    print("wrote", sizes)


if __name__ == "__main__":
    main()
