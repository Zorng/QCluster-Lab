"""Fixture records for quantum-assisted PCA runs (#72), from a REAL live API run (#71).

Run the backend, submit a quantum-assisted PCA run at k = 2 and k = 4 with K-Means, spectral and QAOA
(app/backend/README.md, "Quantum-assisted PCA runs"), then run this from the repository root:

    .venv/bin/python app/frontend/scripts/export_quantum_pca_fixtures.py

It takes the newest complete submission per k from ``results/api`` (the backend's results folder),
wraps each run with the API's own envelope (``qcluster_api.contract.envelope`` with the fit summary)
and writes ``src/fixtures/quantum_pca_runs.json`` with the fit records and the runner's export files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app/backend"))

from qcluster_api.contract import envelope, fit_source, fit_summary, scrub_text  # noqa: E402

RESULTS = ROOT / "results/api"
METHODS = ("kmeans", "spectral", "qaoa")


def main() -> None:
    groups: dict[str, list[dict]] = {}
    for path in RESULTS.glob("run-*/record.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        source = fit_source(record)
        if source:
            groups.setdefault(source, []).append(record)
    chosen: dict[int, tuple[dict, list[dict]]] = {}
    for source, records in groups.items():
        fit = json.loads((RESULTS / "fits" / f"{source}.json").read_text(encoding="utf-8"))
        if len(records) < len(METHODS) or fit["status"] != "completed":
            continue
        k = fit["components"]
        if k not in chosen or fit["created_at"] > chosen[k][0]["created_at"]:
            chosen[k] = (fit, records)
    if set(chosen) != {2, 4}:
        sys.exit(f"need a complete quantum-assisted PCA submission at k = 2 and 4 in {RESULTS}; found {sorted(chosen)}")
    comparisons, runs, fits, exports = [], [], {}, {}
    for k in (2, 4):
        fit, records = chosen[k]
        comparison_id = f"cmp-fixture-qpca-k{k}"
        order = sorted(records, key=lambda r: fit["comparison_run_ids"].index(r["run_id"]))
        summary = fit_summary(fit, fit["representation_id"])
        for record in order:
            runs.append(envelope(record, comparison_id, summary))
            directory = record["outputs"]["artifacts"]["directory"]
            files = {}
            for name in ("record.csv", "summary.csv", "input_features.csv"):
                with (RESULTS / record["run_id"] / name).open(encoding="utf-8", newline="") as handle:
                    files[name] = scrub_text(handle.read(), directory)
            exports[record["run_id"]] = files
        comparisons.append({"comparison_id": comparison_id, "subset_seed": order[0]["dataset"]["selection"]["seed"],
                            "quantum_pca": k, "runs": [{"method": r["method"], "run_id": r["run_id"]} for r in runs[-len(order):]]})
        fits[fit["representation_id"]] = fit
    out = ROOT / "app/frontend/src/fixtures/quantum_pca_runs.json"
    out.write_text(json.dumps({"source": "results/api (live #71 run)", "comparisons": comparisons, "runs": runs,
                               "fits": fits, "exports": exports}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB):",
          [(c["comparison_id"], [r["method"] for r in c["runs"]]) for c in comparisons])


if __name__ == "__main__":
    main()
