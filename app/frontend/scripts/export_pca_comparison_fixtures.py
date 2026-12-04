"""Fixture records for classical-versus-quantum PCA comparisons (#78), from REAL live API runs.

Start the backend (app/backend/README.md), then run from the repository root:

    .venv/bin/python app/frontend/scripts/export_pca_comparison_fixtures.py [--api http://127.0.0.1:8000/api/v1]

It submits one comparison at k = 2 and one at k = 4 on the WDBC preset (8 samples, seed 42;
K-Means, spectral clustering and QAOA with COBYLA, ideal), waits for every run, downloads each
submission's result bundle (#77) and writes ``src/fixtures/pca_comparison_runs.json``: the API's own
envelopes (with ``representation_comparison``), both fit records and the runner's export files.
Nothing is computed or edited here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "app/frontend/src/fixtures/pca_comparison_runs.json"
GRAPH = {"kind": "full_rbf", "sigma": "median_pairwise_distance"}
METHODS = [
    {"method": "kmeans", "config": {"n_init": 10, "random_state": 42}},
    {"method": "spectral", "graph": GRAPH},
    {"method": "qaoa", "graph": GRAPH, "config": {"p": 1, "penalty": 1.0, "optimization_shots": 0, "final_shots": 1024, "seed": 1234},
     "optimizer": {"method": "cobyla"}, "budget": {"max_objective_evaluations": 30, "max_shots": 0}, "initial_parameters": [0.5, 0.5]},
]


def call(api: str, path: str, *, body: dict | None = None, headers: dict | None = None) -> tuple[bytes, dict]:
    request = urllib.request.Request(f"{api}{path}", data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})},
                                     method="GET" if body is None else "POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read(), dict(response.headers)


def run(api: str, k: int) -> dict:
    body = {"dataset_id": "wdbc", "subset": {"n_samples": 8, "seed": 42},
            "preprocessing": {"scaling": "zscore", "pca_components": k, "pca_method": "compare",
                              "quantum_pca": {"preset": "wdbc_full_feature_v1", "seed": 7}},
            "methods": METHODS, "evaluation": {"metrics": ["silhouette", "ari"], "space": "zscore_original_features"}}
    submitted = json.loads(call(api, "/runs", body=body, headers={"Idempotency-Key": f"fixture-{uuid.uuid4()}"})[0])
    while True:
        status = json.loads(call(api, f"/comparisons/{submitted['comparison_id']}")[0])
        if all(r["state"] in ("completed", "failed", "lost") for r in status["runs"]):
            break
        time.sleep(1)
    data, headers = call(api, f"/comparisons/{submitted['comparison_id']}/bundle", headers={"X-Job-Token": submitted["job_token"]})
    if hashlib.sha256(data).hexdigest() != headers.get("X-Bundle-SHA256", headers.get("x-bundle-sha256")):
        raise SystemExit("bundle digest mismatch")
    return json.loads(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/v1")
    api = parser.parse_args().api.rstrip("/")
    comparisons, runs, fits, exports = [], [], {}, {}
    for k in (2, 4):
        bundle = run(api, k)
        comparison_id = f"cmp-fixture-pcacmp-k{k}"
        missing = [r["run_id"] for r in bundle["runs"] if r["envelope"] is None]
        if missing:
            raise SystemExit(f"k = {k}: runs without a record ({missing}); fixtures need a complete pair")
        for item in bundle["runs"]:
            runs.append({**item["envelope"], "comparison_id": comparison_id})
            exports[item["run_id"]] = item["exports"]
        fits.update(bundle["fits"])
        comparisons.append({"comparison_id": comparison_id, "subset_seed": 42, "compare_pca": k,
                            "runs": [{"method": r["method"], "run_id": r["run_id"], "representation": r["representation"]}
                                     for r in bundle["runs"]]})
        agreement = bundle["representation_comparison"]["agreement"]
        print(f"k = {k}: {len(bundle['runs'])} runs, agreement {agreement and round(agreement['subspace_agreement'], 4)}")
    OUT.write_text(json.dumps({"source": "live API, #78 comparison runs (scripts/export_pca_comparison_fixtures.py)",
                               "comparisons": comparisons, "runs": runs, "fits": fits, "exports": exports},
                              separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
