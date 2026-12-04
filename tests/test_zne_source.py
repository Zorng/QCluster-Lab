"""Rebuilding a frozen-parameter ZNE source from saved QAOA run records (#83), on real fixture records."""

import copy
import json
import unittest
from pathlib import Path

from quantum_clustering.noise import GateNoise
from quantum_clustering.zne import run_zne_diagnostic
from quantum_clustering.zne_source import SourceError, check_feasibility, config_for, frozen_source, preset

ROOT = Path(__file__).resolve().parents[1]
RUNS = json.loads((ROOT / "app/frontend/src/fixtures/runs.json").read_text())


def qaoa_record(n_qubits, ideal=True):
    for envelope in RUNS:
        record = envelope["record"]
        noisy = (record["configuration"].get("execution") or {}).get("noise")
        if (record["configuration"].get("solver") or {}).get("name") == "qaoa" and len(record["sample_ids"]) == n_qubits \
                and record["status"] == "completed" and bool(noisy) != ideal:
            return copy.deepcopy(record)
    raise unittest.SkipTest(f"no fixture QAOA record with {n_qubits} qubits")


class ZneSource(unittest.TestCase):
    def test_rebuilds_the_saved_objective_exactly(self):
        record = qaoa_record(8)
        source = frozen_source(record, origin={"kind": "test"})
        config = config_for(ROOT, 2)
        self.assertEqual(check_feasibility(source, config)["qubits"], 8)
        noise = json.loads((ROOT / "configs/noise_experiments.json").read_text())["gate_noise"]
        result = run_zne_diagnostic(source.graph, source.parameters, p=source.p, penalty=source.penalty,
                                    gate_noise=GateNoise(**noise), config=config, dataset=source.dataset,
                                    project_root=ROOT, parameter_source=source.provenance)
        self.assertAlmostEqual(result["outputs"]["exact_ideal_expectation"], source.ideal_expectation, places=8)

    def test_limits_are_enforced_before_simulation(self):
        source = frozen_source(qaoa_record(12), origin={"kind": "test"})
        with self.assertRaises(SourceError) as caught:
            check_feasibility(source, config_for(ROOT, 1))
        self.assertEqual(caught.exception.code, "too_many_qubits")

    def test_incomplete_or_inconsistent_records_name_the_problem(self):
        base = qaoa_record(8)
        cases = {
            "frozen_angles_missing": lambda r: r["outputs"]["qaoa"].update(parameters=[0.1]),
            "objective_mismatch": lambda r: r["configuration"]["objective"].update(formula="something else"),
            "graph_identity_mismatch": lambda r: r["outputs"]["graph"].update(sample_ids=r["sample_ids"][::-1]),
        }
        for code, change in cases.items():
            record = copy.deepcopy(base)
            change(record)
            with self.assertRaises(SourceError, msg=code) as caught:
                frozen_source(record, origin={"kind": "test"})
            self.assertEqual(caught.exception.code, code)
        record = copy.deepcopy(base)
        record["status"] = "failed"
        with self.assertRaises(SourceError):
            frozen_source(record, origin={"kind": "test"})

    def test_preset_bounds_repeats(self):
        self.assertEqual(preset(ROOT)["scales"], [1, 3, 5])
        with self.assertRaises(SourceError):
            config_for(ROOT, 0)
        self.assertEqual(len(config_for(ROOT, 30).seeds), 30)


if __name__ == "__main__":
    unittest.main()
