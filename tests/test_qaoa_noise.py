import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pennylane as qml

from quantum_clustering.data import FeatureData
from quantum_clustering.graphs import build_similarity_graph
from quantum_clustering.interfaces import OptimizationBudget
from quantum_clustering.noise import GateNoise, QAOANoise, ReadoutError
from quantum_clustering.optimizers import OptimizerConfig
from quantum_clustering.qaoa import QAOAConfig, QAOAObjective, run_qaoa_experiment
from quantum_clustering.run_records import load_run

ROOT = Path(__file__).resolve().parents[1]
FEATURES = FeatureData(("a", "b", "c", "d"), ("x", "y"),
                       np.array([[0, 0], [.2, .1], [1.7, 1.5], [1.9, 1.6]]))
GRAPH = build_similarity_graph(FEATURES)
THETA = np.array([.3, .4])


class NoiseSimulationTests(unittest.TestCase):
    def test_zero_noise_matches_statevector_for_normal_and_shifted_circuits(self):
        ideal = QAOAObjective(GRAPH, 1.)
        zero = QAOAObjective(GRAPH, 1., noise=QAOANoise(GateNoise(0, 0), (ReadoutError(0, 0),) * 4))
        self.assertEqual(zero.device.name, "default.mixed")
        angles = ideal.circuit.gate_angles(THETA)
        shifted = angles.copy()
        shifted[0] += np.pi / 2
        for vector in (angles, shifted):
            np.testing.assert_allclose(zero.probabilities_at(vector), ideal.probabilities_at(vector),
                                       atol=1e-10, rtol=0)

    def test_gate_channels_follow_actual_basis_operations_and_affect_output(self):
        gate = GateNoise(.04, .12)
        noisy = QAOAObjective(GRAPH, 1., noise=QAOANoise(gate=gate))
        ideal = QAOAObjective(GRAPH, 1.)
        angles = noisy.circuit.gate_angles(THETA)
        shifted = angles.copy()
        shifted[0] += np.pi / 2
        for vector in (angles, shifted):
            with qml.tape.QuantumTape() as tape:
                noisy.circuit.apply(vector, gate)
                qml.probs(wires=range(4))
            program, _ = noisy.device.preprocess()
            (executed,), _ = program((tape,))
            ops = iter(executed.operations)
            with qml.tape.QuantumTape() as ideal_tape:
                noisy.circuit.apply(vector)
                qml.probs(wires=range(4))
            (decomposed,), _ = program((ideal_tape,))
            self.assertIn("CNOT", [op.name for op in decomposed.operations])
            for expected in decomposed.operations:
                actual = next(ops)
                self.assertEqual(actual.name, expected.name)
                self.assertEqual(actual.wires, expected.wires)
                np.testing.assert_allclose(actual.data, expected.data)
                for wire in actual.wires:
                    channel = next(ops)
                    self.assertEqual(channel.name, "DepolarizingChannel")
                    self.assertEqual(channel.wires.tolist(), [wire])
                    self.assertEqual(channel.data[0], .04 if len(actual.wires) == 1 else .12)
            self.assertIsNone(next(ops, None))
            self.assertGreater(np.max(np.abs(noisy.probabilities_at(vector) - ideal.probabilities_at(vector))), 1e-4)

    def test_both_asymmetric_readout_directions_and_wire_order(self):
        noise = QAOANoise(readout=(ReadoutError(.25, .125), ReadoutError(.5, .375)))
        # Prepared 01. Observed wire 0 changes with .125, wire 1 with .5.
        np.testing.assert_allclose(noise.apply_readout(np.array([0., 1., 0., 0.])),
                                   [.4375, .4375, .0625, .0625], rtol=0, atol=1e-12)
        # Prepared 10. The other conditional probability applies on each wire.
        np.testing.assert_allclose(noise.apply_readout(np.array([0., 0., 1., 0.])),
                                   [.15625, .09375, .46875, .28125], rtol=0, atol=1e-12)
        ideal = QAOAObjective(GRAPH, 1.)
        noise = QAOANoise(readout=(ReadoutError(1, 1),) + (ReadoutError(0, 0),) * 3)
        readout = QAOAObjective(GRAPH, 1., noise=noise)
        angles = ideal.circuit.gate_angles(THETA)
        for shift in (0., np.pi / 2):
            angles[0] += shift
            expected = ideal.probabilities_at(angles).reshape(2, -1)[::-1].reshape(-1)
            np.testing.assert_allclose(readout.probabilities_at(angles), expected, atol=1e-10, rtol=0)

    def test_invalid_noise_settings_and_density_matrix_limit(self):
        with self.assertRaisesRegex(ValueError, "probability"):
            GateNoise(float("nan"), .1)
        with self.assertRaisesRegex(ValueError, "one row per wire"):
            QAOAObjective(GRAPH, 1., noise=QAOANoise(readout=(ReadoutError(0, 0),)))
        with self.assertRaisesRegex(ValueError, "at most 8"):
            QAOANoise(gate=GateNoise(.1, .1)).validate_wires(9)

    def test_readout_gradient_matches_finite_difference_at_shared_angles(self):
        noise = QAOANoise(readout=(ReadoutError(.02, .04), ReadoutError(.01, .025)) * 2)
        objective = QAOAObjective(GRAPH, 1., noise=noise)
        problem = objective.problem()
        plan = problem.gradient_factory(THETA, problem.spec)
        shifted_gradient = plan.weights @ np.array([r.objective(r.parameters).loss for r in plan.requests])
        epsilon = 1e-5
        finite_difference = [
            (objective.exact_expectation(THETA + delta) - objective.exact_expectation(THETA - delta)) / (2 * epsilon)
            for delta in epsilon * np.eye(THETA.size)
        ]
        np.testing.assert_allclose(shifted_gradient, finite_difference, atol=1e-7, rtol=0)


class NoiseRecordTests(unittest.TestCase):
    def run_noise(self, noise, *, output_dir=None):
        return run_qaoa_experiment(
            FEATURES, dataset={"id": "noise_fixture"}, config=QAOAConfig(final_shots=128, seed=49),
            parameters=THETA, noise=noise, parameter_source_run_id="reference-run",
            project_root=ROOT, output_dir=output_dir,
        )

    def test_records_noise_exact_and_sampled_costs_separately(self):
        noise = QAOANoise(GateNoise(.01, .02), (ReadoutError(.01, .02),) * 4, "test fixture")
        with tempfile.TemporaryDirectory() as folder:
            record = self.run_noise(noise, output_dir=folder)
            record = load_run(Path(folder) / record["run_id"] / "record.json")
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["configuration"]["parameters"]["source_run_id"], "reference-run")
        execution = record["configuration"]["execution"]
        self.assertTrue(execution["backend"].endswith("default.mixed"))
        self.assertEqual(execution["noise"], noise.to_dict())
        self.assertFalse(execution["compiled"])
        details = record["outputs"]["qaoa"]
        self.assertIsNone(details["ideal_expected_cost"])
        exact = details["exact_probability_expectation"]
        self.assertEqual(exact["distribution"], "noise_configured")
        self.assertEqual(exact["additional_circuit_executions"], 0)
        self.assertEqual(record["resources"]["final"]["circuit_executions"], 1)
        self.assertEqual(record["resources"]["final"]["shots"], 128)
        self.assertEqual(record["resources"]["training"]["shots"], 0)
        again = self.run_noise(noise)
        self.assertEqual(record["seeds"], again["seeds"])
        self.assertEqual(details["final_sampling"], again["outputs"]["qaoa"]["final_sampling"])

    def test_adam_trains_with_readout_noise_and_charges_shifted_shots(self):
        shots = 32
        # Six graph rotations and four mixer rotations, with two shifts each.
        evaluations = 22  # Initial, twenty shifted circuits, and final monitoring.
        noise = QAOANoise(readout=(ReadoutError(.02, .04),) * 4, readout_source="test fixture")
        options = {
            "dataset": {"id": "noise_fixture"},
            "config": QAOAConfig(optimization_shots=shots, final_shots=128, seed=49),
            "optimizer": OptimizerConfig("adam"),
            "budget": OptimizationBudget(evaluations, evaluations * shots),
            "initial_parameters": THETA,
            "project_root": ROOT,
        }
        record = run_qaoa_experiment(FEATURES, noise=noise, **options)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["configuration"]["execution"]["noise"], noise.to_dict())
        details = record["outputs"]["qaoa"]
        optimizer = details["optimizer_run"]
        self.assertEqual(optimizer["completed_updates"], 1)
        self.assertEqual(optimizer["problem"]["noise"], noise.to_dict())
        self.assertEqual(optimizer["usage_by_purpose"]["gradient"]["circuit_executions"], 20)
        self.assertEqual(record["resources"]["training"]["circuit_executions"], evaluations)
        self.assertEqual(record["resources"]["training"]["shots"], evaluations * shots)
        self.assertEqual(record["resources"]["final"]["shots"], 128)
        self.assertIsNone(details["ideal_expected_cost"])
        self.assertEqual(details["exact_probability_expectation"]["distribution"], "noise_configured")
        with self.assertRaisesRegex(ValueError, "gate-noise experiments require fixed parameters"):
            run_qaoa_experiment(FEATURES, noise=QAOANoise(gate=GateNoise(.01, .01)), **options)

    def test_failure_keeps_final_work_already_consumed(self):
        with mock.patch("quantum_clustering.qaoa.decode_counts", side_effect=RuntimeError("fixture failure")):
            record = self.run_noise(QAOANoise(gate=GateNoise(.01, .02)))
        self.assertEqual(record["status"], "failed")
        self.assertIn("fixture failure", record["failure_reason"])
        self.assertEqual(record["resources"]["final"]["circuit_executions"], 1)
        self.assertEqual(record["resources"]["final"]["shots"], 128)

    def test_all_one_group_stays_invalid(self):
        readout = QAOANoise(readout=(ReadoutError(1, 0),) * 4)
        record = self.run_noise(readout)
        self.assertEqual(record["status"], "completed")
        self.assertFalse(record["validity"]["valid"])
        self.assertIsNone(record["outputs"]["qaoa"]["final_sampling"]["selected"])
        self.assertEqual(record["resources"]["final"]["shots"], 128)
