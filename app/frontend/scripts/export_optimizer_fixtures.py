"""Fixture records for multi-optimizer QAOA submissions, from REAL Notebook 16 output.

Notebook 16 (``results/optimizer_comparison/evaluation-*``) trains QAOA with COBYLA, SPSA and Adam on
matched subsets. This takes one matched set (exact-expectation training, subset 4801, repeat 1),
wraps each record with the API's own envelope (``qcluster_api.contract.envelope``) and writes
``src/fixtures/optimizer_runs.json`` with the runner's export files. Fixture mode replays them for
optimized QAOA requests, matched by optimizer and noise condition.

Run from the repository root after running Notebook 16:

    .venv/bin/python app/frontend/scripts/export_optimizer_fixtures.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app/backend"))

from qcluster_api.contract import envelope, scrub_text  # noqa: E402

COMPARISON_ID = "cmp-fixture-optimizers"
CONDITION, SUBSET, REPEAT = "exact_reference", "4801", "1"


def main() -> None:
    studies = sorted((ROOT / "results/optimizer_comparison").glob("evaluation-*"))
    if not studies:
        sys.exit("run notebooks/16_optimizer_comparison.ipynb first")
    study = studies[-1]
    with (study / "attempts.csv").open(encoding="utf-8", newline="") as source:
        attempts = [row for row in csv.DictReader(source)
                    if row["condition"] == CONDITION and row["subset_seed"] == SUBSET and row["repeat"] == REPEAT]
    order = {"cobyla": 0, "spsa": 1, "adam": 2}
    attempts.sort(key=lambda row: order[row["optimizer"]])
    if [row["optimizer"] for row in attempts] != ["cobyla", "spsa", "adam"]:
        sys.exit(f"expected one matched COBYLA/SPSA/Adam set in {study.name}")
    runs, exports = [], {}
    for row in attempts:
        folder = study / "runs" / row["run_id"]
        record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
        runs.append(envelope(record, COMPARISON_ID))
        directory = record["outputs"]["artifacts"]["directory"]
        files = {}
        # record.csv repeats the whole record (with its training trace); fixture mode serves record.json
        # instead and says record.csv downloads in live mode. Records themselves are kept unchanged.
        for name in ("summary.csv", "input_features.csv"):
            with (folder / name).open(encoding="utf-8", newline="") as handle:
                files[name] = scrub_text(handle.read(), directory)
        exports[row["run_id"]] = files
    out = ROOT / "app/frontend/src/fixtures/optimizer_runs.json"
    out.write_text(json.dumps({
        "source": f"results/optimizer_comparison/{study.name} ({CONDITION}, subset {SUBSET}, repeat {REPEAT})",
        "comparison": {"comparison_id": COMPARISON_ID, "subset_seed": int(SUBSET), "optimizers": True,
                       "runs": [{"method": "qaoa", "run_id": r["run_id"]} for r in runs]},
        "runs": runs, "exports": exports,
    }, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1e3:.0f} kB):",
          [(r["record"]["configuration"]["optimizer"]["method"], r["run_id"][:12]) for r in runs])


if __name__ == "__main__":
    main()
