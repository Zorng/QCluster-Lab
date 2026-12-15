import json
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from quantum_clustering.extended_benchmark import METHODS, plan_cases
from quantum_clustering.interfaces import WeightedGraph
from quantum_clustering.noise import QAOANoise, ReadoutError
from quantum_clustering.qaoa import QAOAObjective


class ExtendedBenchmarkTests(unittest.TestCase):
    def test_planned_grid_counts(self):
        config_path = Path(__file__).resolve().parents[1] / "configs/extended_benchmark.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        cases = plan_cases(config)
        self.assertEqual(len(cases) * len(METHODS), 270)
        at_eight = sum(case.samples == config["noisy_subset_size"] for case in cases)
        self.assertEqual(270 + at_eight * len(METHODS[2:]) * 3, 432)
        self.assertEqual({case.samples for case in plan_cases(config, pilot=True)}, {8, 16})

    @unittest.skipUnless(find_spec("pennylane_lightning"), "Lightning backend is optional")
    def test_statevector_backends_agree_for_shared_and_shifted_angles(self):
        graph = WeightedGraph(("a", "b", "c"), np.array([[0, .2, .5], [.2, 0, .7], [.5, .7, 0]]))
        readout = QAOANoise(readout=(ReadoutError(.03, .01),) * 3)
        for noise in (None, readout):
            reference = QAOAObjective(graph, 1.0, noise=noise)
            lightning = QAOAObjective(graph, 1.0, noise=noise, statevector_backend="lightning.qubit")
            for theta in (np.array([.2, .2]), np.array([-.4, .7])):
                np.testing.assert_allclose(reference.probabilities(theta), lightning.probabilities(theta), atol=1e-12)
                expanded = reference.circuit.gate_angles(theta)
                expanded[0] += np.pi / 2
                np.testing.assert_allclose(reference.probabilities_at(expanded), lightning.probabilities_at(expanded),
                                           atol=1e-12)
