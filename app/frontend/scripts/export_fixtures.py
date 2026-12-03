"""Export the fixture responses the React interface uses in fixture mode (Issue #25).

Every payload follows docs/application_contract.md (Issue #24). Run records are **real**
records produced by the existing pipeline, not invented results:

* two WDBC subsets from the configured end-to-end comparison (Issue #40), one where the
  three methods agree and one where they differ, so the UI shows both cases;
* one failed and one completed-but-invalid record from the synthetic fixture runner (#11).

As the contract requires, the API envelope removes the absolute artifact directory.
The display projection is the contract's proposal (open decision 3): PCA-2 of the shared
evaluation space, labelled as a display projection, not the clustering representation.

Run from the repository root with the project environment and the downloaded dataset:

    .venv/bin/python app/frontend/scripts/export_fixtures.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app/backend"))

# Response shapes are shared with the live API (Issue #39), so fixture mode cannot drift from it.
from qcluster_api.contract import capabilities as _capabilities, envelope, validation_from_data  # noqa: E402

from quantum_clustering.comparison import (  # noqa: E402
    file_sha256, load_comparison_config, run_comparison, settings_from_config,
)
from quantum_clustering.data import FEATURE_NAMES, load_wdbc, select_subset  # noqa: E402
from quantum_clustering.experiments import load_configuration, run_fixture_experiment  # noqa: E402
from quantum_clustering.run_records import method_of, summary_rows  # noqa: E402

OUT = ROOT / "app/frontend/src/fixtures"
SUBSET_SEEDS = (0, 7)   # seed 0: methods mostly agree; seed 7: they differ
EXPORTS = ("record.json", "record.csv", "summary.csv", "input_features.csv")


def saved_exports(record: dict) -> dict:
    """The runner's own exported files, with the absolute server directory removed."""
    directory = record["outputs"]["artifacts"]["directory"]
    files = {}
    for name in ("record.csv", "summary.csv", "input_features.csv"):
        with (Path(directory) / name).open(encoding="utf-8", newline="") as source:   # keep CRLF as written
            text = source.read()
        files[name] = text.replace(json.dumps(directory)[1:-1], "").replace(directory, "")
    return files


def capabilities() -> dict:
    return _capabilities(ROOT)


def dataset_validation(features, labels, checksum: str, expected: str) -> dict:
    return validation_from_data("wdbc", features, labels, name="UCI WDBC", license_="CC BY 4.0",
                                checksum=checksum, documented=expected)


def broken_dataset_validation(raw: Path) -> dict:
    """Run the real loader on a copy with one value removed, so the UI can show a real failure."""
    lines = raw.read_text(encoding="utf-8").splitlines()
    row = 17
    fields = lines[row - 1].split(",")
    fields[3] = ""                      # column 4 = second feature, texture_mean
    lines[row - 1] = ",".join(fields)
    with tempfile.TemporaryDirectory() as temporary:
        broken = Path(temporary) / "wdbc_missing_value.data"
        broken.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            load_wdbc(broken)
            message = "loader accepted the file"
        except ValueError as exc:
            message = str(exc)
    return {"dataset_id": "wdbc-missing-value-demo", "valid": False,
            "source": {"name": "WDBC copy with one value removed (fixture demo)", "license": "CC BY 4.0",
                       "sha256": None, "checksum_matches_documented": False},
            "n_rows": None, "id_field": None, "features": [], "reference": None, "checks": None,
            "problems": [{"row": row, "column": FEATURE_NAMES[1], "code": "missing_value",
                          "message": message.rstrip(".") + ". Missing values are rejected; there is no imputation."}]}


def full_dataset_run(features, labels, checksum: str, output_dir: str) -> dict:
    """A real K-Means run on all 569 rows: the largest subset the contract allows (break-ui worst case)."""
    from quantum_clustering.evaluation import prepare_evaluation_space
    from quantum_clustering.kmeans import run_kmeans_experiment

    record = run_kmeans_experiment(
        features, dataset={"id": "wdbc", "sha256": checksum,
                           "selection": {"method": "all_rows", "n_samples": len(features.sample_ids),
                                         "seed": None, "labels_used": False}},
        scaling="zscore", pca_components=2, evaluation_space=prepare_evaluation_space(features),
        evaluation_labels=labels, project_root=ROOT, output_dir=output_dir)
    return envelope(record, "cmp-worst-case-full-dataset")


def noise_comparison(features, labels, checksum: str, output_dir: str) -> list[dict]:
    """Real #49 noise runs: frozen angles from an ideal optimized run, re-run ideal / gate / readout / both.

    Follows configs/noise_experiments.json and notebook 17 (8-sample WDBC subset 4801, same seed per
    condition so the comparison is paired). Gate noise is limited to 8 qubits.
    """
    import numpy as np
    from quantum_clustering.evaluation import prepare_evaluation_space
    from quantum_clustering.graphs import GraphConfig
    from quantum_clustering.interfaces import OptimizationBudget
    from quantum_clustering.noise import GateNoise, QAOANoise, ReadoutError
    from quantum_clustering.optimizers import OptimizerConfig
    from quantum_clustering.qaoa import QAOAConfig, run_qaoa_experiment

    settings = json.loads((ROOT / "configs/noise_experiments.json").read_text(encoding="utf-8"))
    subset = select_subset(features, 8, settings["wdbc_source"]["subset_seed"])
    common = dict(dataset={"id": "wdbc", "sha256": checksum,
                           "selection": {"method": "select_subset", "n_samples": 8,
                                         "seed": settings["wdbc_source"]["subset_seed"], "labels_used": False}},
                  graph_config=GraphConfig("full_rbf"), scaling="zscore", pca_components=2,
                  evaluation_space=prepare_evaluation_space(features, evaluation_features=subset),
                  evaluation_labels=labels, project_root=ROOT, output_dir=output_dir)
    trained = run_qaoa_experiment(subset, config=QAOAConfig(p=1, penalty=1.0, final_shots=1024, seed=4901),
                                  optimizer=OptimizerConfig("cobyla"), budget=OptimizationBudget(60, 0),
                                  initial_parameters=np.array([0.2, 0.2]), **common)
    angles = np.array(trained["outputs"]["qaoa"]["parameters"])
    gate = GateNoise(**settings["gate_noise"])
    readout = tuple(ReadoutError(**row) for row in settings["readout_noise"]["wires"][:8])
    source = settings["readout_noise"]["source"]
    conditions = {
        "ideal": None,
        "gate": QAOANoise(gate=gate),
        "readout": QAOANoise(readout=readout, readout_source=source),
        "gate_and_readout": QAOANoise(gate=gate, readout=readout, readout_source=source),
    }
    runs = [envelope(trained, "cmp-fixture-noise")]
    for name, noise in conditions.items():
        record = run_qaoa_experiment(subset, config=QAOAConfig(p=1, penalty=1.0, final_shots=1024, seed=4901),
                                     parameters=angles, noise=noise, parameter_source_run_id=trained["run_id"], **common)
        runs.append(envelope(record, "cmp-fixture-noise"))
    return runs


def main() -> None:
    config = load_comparison_config(ROOT / "configs/end_to_end_comparison.json")
    config["subsets"]["seeds"] = list(SUBSET_SEEDS)
    settings = settings_from_config(config)
    raw = ROOT / config["dataset"]["path"]
    checksum = file_sha256(raw)
    features, labels = load_wdbc(raw)

    runs, comparisons, exports = [], [], {}
    with tempfile.TemporaryDirectory() as temporary:
        records = run_comparison(features, labels, settings, source_sha256=checksum, project_root=ROOT,
                                 output_dir=temporary)
        for seed in SUBSET_SEEDS:
            comparison_id = f"cmp-fixture-wdbc-seed{seed}"
            group = [r for r in records if r["dataset"]["selection"]["seed"] == seed]
            comparisons.append({"comparison_id": comparison_id, "subset_seed": seed,
                                "runs": [{"method": method_of(r), "run_id": r["run_id"]} for r in group]})
            runs += [envelope(r, comparison_id) for r in group]
            exports.update({r["run_id"]: saved_exports(r) for r in group})
        worst = full_dataset_run(features, labels, checksum, temporary)
        noisy = noise_comparison(features, labels, checksum, temporary)
        runs += noisy
        exports.update({run["run_id"]: saved_exports(run["record"] | {"outputs": {**run["record"]["outputs"], "artifacts": {"directory": str(Path(temporary) / run["run_id"])}}}) for run in noisy})
        comparisons.append({"comparison_id": "cmp-fixture-noise", "subset_seed": None, "noise": True,
                            "runs": [{"method": method_of(r["record"]), "run_id": r["run_id"]} for r in noisy]})
        fixture_config = load_configuration(ROOT / "configs/fixture_experiment.json")
        for outcome in ("failed", "invalid"):
            fixture_config["solver"]["outcome"] = outcome
            record = run_fixture_experiment(fixture_config, project_root=ROOT, output_dir=temporary)
            runs.append(envelope(record, f"cmp-fixture-{outcome}"))
            exports[record["run_id"]] = saved_exports(record)
            comparisons.append({"comparison_id": f"cmp-fixture-{outcome}", "subset_seed": None,
                                "runs": [{"method": "fixture", "run_id": record["run_id"]}]})

    OUT.mkdir(parents=True, exist_ok=True)
    write = lambda name, value: (OUT / name).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    write("capabilities.json", capabilities())
    write("datasets.json", {"datasets": [
        {"dataset_id": "wdbc", "name": "WDBC breast cancer (UCI)", "license": "CC BY 4.0",
         "n_rows": len(features.sample_ids)},
        {"dataset_id": "wdbc-missing-value-demo", "name": "Fixture demo: WDBC copy with a missing value",
         "license": "CC BY 4.0", "n_rows": None, "demo": "shows the validation-failure state"}]})
    write("dataset_validation.json", {
        "wdbc": dataset_validation(features, labels, checksum, config["dataset"]["sha256"]),
        "wdbc-missing-value-demo": broken_dataset_validation(raw)})
    (OUT / "runs.json").write_text(json.dumps(runs, separators=(",", ":")) + "\n", encoding="utf-8")
    write("comparisons.json", comparisons)
    # GET /runs lists the newest attempt first.
    newest_first = sorted((run["record"] for run in runs), key=lambda r: r["timing"]["finished_at_utc"], reverse=True)
    write("run_summaries.json", summary_rows(newest_first))
    # Dev-only worst-case data for the break-ui toggle (src/fixtures/scenarios.ts), loaded lazily.
    (OUT / "worst_case_runs.json").write_text(json.dumps([worst], separators=(",", ":")) + "\n", encoding="utf-8")
    (OUT / "exports.json").write_text(json.dumps(exports, separators=(",", ":")) + "\n", encoding="utf-8")
    write("provenance.json", {"generated_by": "app/frontend/scripts/export_fixtures.py",
                              "comparison_config": "configs/end_to_end_comparison.json",
                              "subset_seeds": list(SUBSET_SEEDS), "dataset_sha256": checksum,
                              "note": "Real pipeline records; fixture mode replays them and executes nothing."})
    print(f"wrote {len(runs)} run envelopes to {OUT.relative_to(ROOT)}")
    # Re-simulate every QAOA record and refresh the circuit reference the frontend test checks against.
    import check_circuits  # noqa: PLC0415  (same folder)
    check_circuits.main()


if __name__ == "__main__":
    main()
