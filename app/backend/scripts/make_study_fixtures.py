"""Build small, committed study fixtures from REAL notebook exports (Issue #65).

The saved studies live in the Git-ignored ``results/`` folder and are large (Notebook 22's study is
about 23 MB). This script copies the real exports into ``app/backend/tests/fixtures/studies/``
(the same folder layout as ``results/``) and trims only bulk the application does not read:

* Notebook 20 ``comparison.json``: per-sample scores, axes, means and measurement histograms;
* Notebook 21 records: per-seed sample batches (seeds, estimates' reasons and summaries stay);
  ``shot_batches.csv`` keeps its header and first 12 rows;
* Notebook 22 study: all tables, the figure, the config and every fit record (scores and
  measurement histograms removed); the manifest keeps only the first 2 run records (and their folders), so the counts it reports
  and the tables still describe all 144 attempts;
* Notebook 05 ``comparison.json``: per-sample fields of the earlier two-feature study;
* Notebook 16 optimizer comparison: config, all tables and convergence plots, but none of its run
  folders (each record carries a long training trace); its run files are listed as missing.

It then derives the documented edge cases the readers must handle, from the same real files:

* ``full_feature_pca`` is the real Notebook 20 export with no changes besides trimming;
* ``zne_experiments/study-<skip>`` is a REAL run whose WDBC replay was skipped (no source set);
* ``edge/failed_fit/full_feature_pca``: one k = 4 fit marked failed with a reason (derived);
* ``edge/missing/full_feature_pca_clustering/study-…``: a study folder without ``study.json``
  (what an interrupted Notebook 22 leaves, since the manifest is written last);
* ``edge/malformed/full_feature_pca_clustering/study-…``: ``study.json`` cut off mid-file.

Run from the repository root after running the notebooks (see app/backend/README.md):

    .venv/bin/python app/backend/scripts/make_study_fixtures.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results"
OUT = ROOT / "app/backend/tests/fixtures/studies"
KEEP_RUNS = 2
# Derived edge cases get their own IDs, so they can be shown next to the real studies.
EDGE_MISSING = "study-" + "0" * 29 + "e01"
EDGE_MALFORMED = "study-" + "0" * 29 + "e02"


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8")


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def one(pattern: str) -> Path:
    found = sorted(RESULTS.glob(pattern))
    if not found:
        sys.exit(f"missing {pattern}: run the notebook that writes it first (see the module docstring)")
    return found[-1]


def full_feature_pca(target: Path) -> dict:
    data = json.loads((RESULTS / "full_feature_pca/comparison.json").read_text(encoding="utf-8"))
    for run in data["runs"]:
        quantum = run["quantum"]
        for key in ("sample_ids", "feature_names", "mean", "axis", "scores"):
            quantum.pop(key, None)
        for key in ("discovery_histogram", "tomography_outcomes", "accepted_per_basis"):
            quantum.get("diagnostics", {}).pop(key, None)
    data["scaler"] = {k: v for k, v in data["scaler"].items() if not isinstance(v, list)}
    write_json(target / "comparison.json", data)
    for name in ("metrics.csv", "variance.png"):
        copy(RESULTS / "full_feature_pca" / name, target / name)
    return data


def zne(source: Path, target: Path) -> None:
    for name in ("fixture.json", "wdbc.json"):
        record = json.loads((source / name).read_text(encoding="utf-8"))
        for repeat in record["outputs"].get("repeats", []):
            repeat.pop("samples", None)
        record.pop("sample_ids", None)
        write_json(target / name, record)
    for name in ("summary.csv", "circuit_stages.csv", "zne_experiments.json", "noise_experiments.json",
                 "fixture_diagnostic.png", "wdbc_diagnostic.png"):
        if (source / name).is_file():
            copy(source / name, target / name)
    lines = (source / "shot_batches.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    (target / "shot_batches.csv").write_text("".join(lines[:13]), encoding="utf-8")


def pca_clustering(source: Path, target: Path) -> None:
    manifest = json.loads((source / "study.json").read_text(encoding="utf-8"))
    for name in (manifest["config_path"], *manifest["tables"].values(), *manifest["figures"].values()):
        copy(source / name, target / name)
    for fit in manifest["fit_records"]:
        record = json.loads((source / fit["record_path"]).read_text(encoding="utf-8"))
        record.pop("scores", None)
        record.pop("identity", None)
        fitted = record.get("fit") or {}
        for key in ("sample_ids", "feature_names", "mean", "axis"):
            fitted.pop(key, None)
        for key in ("discovery_histogram", "tomography_outcomes", "accepted_per_basis"):
            (fitted.get("diagnostics") or {}).pop(key, None)
        write_json(target / fit["record_path"], record)
    manifest["run_records"] = manifest["run_records"][:KEEP_RUNS]
    for run in manifest["run_records"]:
        folder = Path(run["path"]).parent
        for name in ("record.json", "record.csv", "summary.csv", "input_features.csv"):
            copy(source / folder / name, target / folder / name)     # real files: they keep the D:\ paths to scrub
    for key in ("raw", "scaled"):
        manifest["dataset"][key] = {k: v for k, v in manifest["dataset"][key].items() if k not in ("sample_ids",)}
    manifest["scaler"] = {k: v for k, v in manifest["scaler"].items() if not isinstance(v, list)}
    write_json(target / "study.json", manifest)


def two_feature_pca(target: Path) -> None:
    source = RESULTS / "pca_comparison"
    data = json.loads((source / "comparison.json").read_text(encoding="utf-8"))
    for study in data["studies"]:
        study["comparison"] = {k: v for k, v in study["comparison"].items()
                               if k in ("summary", "timing", "execution_note")}
        study["quantum_run_records"] = [{k: r[k] for k in ("run_id", "status", "failure_reason")} for r in study["quantum_run_records"]]
    write_json(target / "comparison.json", data)
    for name in ("attempts.csv", "summaries.csv", "pca_comparison.png"):
        copy(source / name, target / name)


def optimizer_comparison(source: Path, target: Path) -> None:
    for name in ("optimizer_comparison.json", "summary.csv", "attempts.csv", "budget_preflight.csv", "exact_diagnostics.csv",
                 "convergence_exact_reference.png", "convergence_ideal_finite_shot.png"):
        if (source / name).is_file():
            copy(source / name, target / name)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    real = OUT / "real"
    nb20 = full_feature_pca(real / "full_feature_pca")
    zne_studies = sorted((RESULTS / "zne_experiments").glob("study-*"))
    for study in zne_studies:
        zne(study, real / "zne_experiments" / study.name)
    nb22 = one("full_feature_pca_clustering/study-*")
    pca_clustering(nb22, real / "full_feature_pca_clustering" / nb22.name)
    two_feature_pca(real / "pca_comparison")
    nb16 = one("optimizer_comparison/evaluation-*")
    optimizer_comparison(nb16, real / "optimizer_comparison" / nb16.name)

    # Edge cases derived from the same real exports.
    failed = json.loads((real / "full_feature_pca/comparison.json").read_text(encoding="utf-8"))
    run = next(r for r in failed["runs"] if r["k"] == 4)
    run["quantum"].update(status="failed", reason="derived fixture: phase peaks unresolved (merged boundary)")
    run["metrics"] = None
    failed["study_id"] = f"{failed['study_id']}-derived-failed-fit"
    summary = failed["summary"]["4"]
    summary.update(completed=summary["completed"] - 1, failed=summary["failed"] + 1, reasons=[run["quantum"]["reason"]])
    write_json(OUT / "edge/failed_fit/full_feature_pca/comparison.json", failed)

    # The study folder as an interrupted run leaves it: tables written, manifest not yet.
    missing = OUT / "edge/missing/full_feature_pca_clustering" / EDGE_MISSING
    for name in ("config.json", "attempts.csv"):
        copy(real / "full_feature_pca_clustering" / nb22.name / name, missing / name)
    malformed = OUT / "edge/malformed/full_feature_pca_clustering" / EDGE_MALFORMED
    text = (real / "full_feature_pca_clustering" / nb22.name / "study.json").read_text(encoding="utf-8")
    malformed.mkdir(parents=True)
    (malformed / "study.json").write_text(text[: len(text) // 2], encoding="utf-8")

    write_json(OUT / "SOURCES.json", {
        "note": "Trimmed copies of real notebook exports; see app/backend/scripts/make_study_fixtures.py.",
        "full_feature_pca": {"study_id": nb20["study_id"], "code": nb20["code"].get("git_commit")},
        "zne": [s.name for s in zne_studies], "pca_clustering": nb22.name, "optimizer_comparison": nb16.name,
        "edge": {"failed_fit": failed["study_id"], "missing": EDGE_MISSING, "malformed": EDGE_MALFORMED},
    })
    total = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"wrote {OUT.relative_to(ROOT)} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
