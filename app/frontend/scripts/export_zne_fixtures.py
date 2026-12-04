"""Fixture ZNE diagnostics (#83), computed by the REAL live API from the fixture QAOA runs.

Start the backend (app/backend/README.md), then from the repository root:

    .venv/bin/python app/frontend/scripts/export_zne_fixtures.py [--api http://127.0.0.1:8000/api/v1]

For every completed fixture QAOA run with at most 8 qubits, it sends the run as a ``source_bundle``
(the same path a browser uses when the server no longer holds the source), waits for the diagnostic
and writes ``src/fixtures/zne_diagnostics.json``: ``{"by_source": {run_id: diagnostic record}}``.
Nothing is computed or edited here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "src/fixtures"
FILES = ("runs.json", "optimizer_runs.json", "quantum_pca_runs.json", "pca_comparison_runs.json")


def call(api, path, body=None, key=None):
    headers = {"Content-Type": "application/json", **({"Idempotency-Key": key} if key else {})}
    request = urllib.request.Request(f"{api}{path}", data=None if body is None else json.dumps(body).encode(),
                                     headers=headers, method="GET" if body is None else "POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def envelopes():
    for name in FILES:
        data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
        yield from data if isinstance(data, list) else data["runs"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/v1")
    api = parser.parse_args().api.rstrip("/")
    out, refused = {}, {}
    for envelope in envelopes():
        record = envelope["record"]
        if (record["configuration"].get("solver") or {}).get("name") != "qaoa" or record["status"] != "completed" \
                or len(record["sample_ids"]) > 8 or record["run_id"] in out:
            continue
        bundle = {"kind": "qcluster_result_bundle", "bundle_version": 1, "api_version": "1", "comparison_id": "cmp-fixture",
                  "submitted_at": None, "finished_at": None, "complete": True, "fits": {}, "demonstration": True,
                  "runs": [{"run_id": record["run_id"], "method": "qaoa", "noise": None, "optimizer": None, "state": "completed",
                            "error": None, "submitted_at": None, "started_at": None, "finished_at": None,
                            "envelope": envelope, "exports": {}}]}
        text = json.dumps(bundle)
        try:
            submitted = call(api, "/diagnostics/zne", {"source_run_id": record["run_id"], "repeats": 30,
                                                      "source_bundle": {"text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}},
                             key=f"fixture-{uuid.uuid4()}")
        except urllib.error.HTTPError as error:
            refused[record["run_id"]] = json.loads(error.read())["error"]["message"]
            continue
        while True:
            diagnostic = call(api, f"/diagnostics/{submitted['diagnostic_id']}")
            if diagnostic["state"] in ("completed", "failed", "lost"):
                break
            time.sleep(1)
        out[record["run_id"]] = diagnostic["record"]
        print(record["run_id"], diagnostic["state"], diagnostic["record"] and diagnostic["record"]["status"])
    (FIXTURES / "zne_diagnostics.json").write_text(json.dumps({"source": "live API (#83), scripts/export_zne_fixtures.py",
                                                              "by_source": out}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} diagnostics; refused: {refused}")


if __name__ == "__main__":
    main()
