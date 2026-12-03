import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pennylane as qml

from quantum_clustering.noise import GateNoise, QAOANoise, ZNE_SCALES
from quantum_clustering.qaoa import QAOAObjective
from quantum_clustering.zne import ZNE_INTERCEPT_WEIGHTS, ZNEConfig, _simulate, _tape, run_zne_diagnostic
from quantum_clustering.zne_study import _fixture

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs/noise_experiments.json").read_text(encoding="utf-8"))
INPUTS = _fixture(PROTOCOL)
NOISE = GateNoise(**PROTOCOL["gate_noise"])


class FoldingTests(unittest.TestCase):
    def test_folds_survive_preprocessing_and_keep_noise_on_every_wire(self):
        objective = QAOAObjective(INPUTS["graph"], INPUTS["penalty"], noise=QAOANoise(gate=NOISE))
        circuit = objective.circuit
        angles = circuit.gate_angles(np.array(INPUTS["parameters"]))
        original = _tape(circuit, angles, 1, None).operations
        program, _ = objective.device.preprocess()
        for scale in ZNE_SCALES:
            (tape,), _ = program((_tape(circuit, angles, scale, NOISE),))
            executed = iter(tape.operations)
            for gate in original:
                for occurrence in range(scale):
                    copy = next(executed)
                    self.assertEqual((copy.name, copy.wires), (gate.name, gate.wires))
                    np.testing.assert_allclose(copy.data, (-1)**occurrence * np.array(gate.data))
                    for wire in copy.wires:
                        channel = next(executed)
                        self.assertEqual((channel.name, tuple(channel.wires)), ("DepolarizingChannel", (wire,)))
                        rate = NOISE.after_one_qubit if len(copy.wires) == 1 else NOISE.per_wire_after_two_qubit
                        self.assertEqual(channel.data[0], rate)
            self.assertIsNone(next(executed, None))
        self.assertTrue(all(op.name != "IsingZZ" for op in original))

    def test_first_order_rule_is_fixed_and_unclipped(self):
        # This line has intercept -2 despite all sampled scale means being positive.
        self.assertAlmostEqual(np.dot(ZNE_INTERCEPT_WEIGHTS, [1, 7, 13]), -2)


class DiagnosticTests(unittest.TestCase):
    def run_fixture(self, **config):
        return run_zne_diagnostic(**INPUTS, gate_noise=NOISE,
                                  config=ZNEConfig(seeds=(61, 62, 63), **config), project_root=ROOT)

    def test_reference_scale_one_compatibility_and_shot_accounting(self):
        record = self.run_fixture(total_shots=60)
        self.assertEqual(record["status"], "completed", record["failure_reason"])
        self.assertEqual(record["configuration"]["frozen_parameters"], INPUTS["parameters"])
        self.assertIsNone(record["configuration"]["noise"]["readout"])
        outputs = record["outputs"]
        self.assertLess(max(outputs["fixture_unitary_max_errors"].values()), 1e-10)
        old = QAOAObjective(INPUTS["graph"], INPUTS["penalty"], noise=QAOANoise(gate=NOISE))
        self.assertAlmostEqual(outputs["circuit_stages"][1]["expectation"],
                               old.exact_expectation(INPUTS["parameters"]), places=10)
        ideal = QAOAObjective(INPUTS["graph"], INPUTS["penalty"])
        self.assertAlmostEqual(outputs["exact_ideal_expectation"], ideal.exact_expectation(INPUTS["parameters"]))
        self.assertEqual(record["resources"]["diagnostic"],
                         {"objective_evaluations": 0, "circuit_executions": 4, "shots": 360, "gradient_evaluations": 0})
        for repeat in outputs["repeats"]:
            rows = repeat["samples"]
            self.assertEqual([row["shots"] for row in rows], [60, 20, 20, 20])
            self.assertEqual(len({row["child_seed"] for row in rows}), 4)
            self.assertAlmostEqual(repeat["zne"], np.dot(ZNE_INTERCEPT_WEIGHTS, [row["estimate"] for row in rows[1:]]))
        replay = self.run_fixture(total_shots=60)
        self.assertEqual(replay["outputs"]["summary"], outputs["summary"])

    def test_failed_scale_keeps_baseline_and_records_discarded_batches(self):
        def fail_scale_three(circuit, angles, scale, model, row):
            if scale == 3:
                row["circuit_execution_attempts"] = 1
                raise RuntimeError("synthetic simulator error")
            return _simulate(circuit, angles, scale, model, row)

        with patch("quantum_clustering.zne._simulate", side_effect=fail_scale_three):
            record = self.run_fixture(total_shots=60)
        self.assertEqual(record["status"], "failed")
        self.assertIn("synthetic simulator error", record["failure_reason"])
        stage = record["outputs"]["circuit_stages"][2]
        self.assertEqual((stage["status"], stage["circuit_execution_attempts"], stage["circuit_executions"]), ("failed", 1, 0))
        repeat = record["outputs"]["repeats"][0]
        self.assertIsNone(repeat["zne"])
        self.assertIsNotNone(repeat["unmitigated"])
        self.assertEqual([row["status"] for row in repeat["samples"]], ["completed", "discarded", "skipped", "discarded"])
        self.assertEqual(record["resources"]["diagnostic"]["shots"], 300)
        self.assertIsNone(record["outputs"]["summary"][0]["rmse"])

    def test_gate_limit_records_skips_without_spending_shots(self):
        record = self.run_fixture(max_gates_per_circuit=1)
        self.assertIn("gate limit", record["failure_reason"])
        self.assertEqual([row["status"] for row in record["outputs"]["circuit_stages"]], ["skipped"] * 4)
        self.assertEqual(record["resources"]["diagnostic"]["shots"], 0)
