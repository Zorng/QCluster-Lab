"""Ground truth for the frontend's circuit drawing (Circuit tab).

For every QAOA run in ``src/fixtures/runs.json`` this script

1. rebuilds the graph, penalty, depth, angles and noise model **from the record alone** (exactly
   what the browser has), re-simulates with the package's own ``QAOAObjective`` and checks the
   exact expectation equals the value the run recorded. That proves the record holds everything
   needed and that the browser reads the right fields;
2. records the operations PennyLane actually queues for that circuit (gates *and* noise channels,
   with wires and parameters) into ``src/state/circuit_reference.json``.

``src/state/circuit.test.ts`` then requires the TypeScript reconstruction to produce the same
operation list. Run from the repository root:

    .venv/bin/python app/frontend/scripts/check_circuits.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pennylane as qml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from quantum_clustering.graphs import WeightedGraph  # noqa: E402
from quantum_clustering.noise import GateNoise, QAOANoise, ReadoutError  # noqa: E402
from quantum_clustering.qaoa import QAOAObjective  # noqa: E402

FIXTURES = ROOT / "app/frontend/src/fixtures"
REFERENCE = ROOT / "app/frontend/src/state/circuit_reference.json"
TOLERANCE = 1e-9


def noise_from_record(execution: dict) -> QAOANoise | None:
    noise = execution.get("noise")
    if not noise:
        return None
    gate = noise.get("gate")
    readout = noise.get("readout")
    return QAOANoise(
        gate=None if gate is None else GateNoise(gate["after_one_qubit"], gate["per_wire_after_two_qubit"], gate["source"]),
        readout=() if readout is None else tuple(ReadoutError(w["p_meas0_prep1"], w["p_meas1_prep0"]) for w in readout["wires"]),
        readout_source=None if readout is None else readout["source"],
    )


def check(envelope: dict) -> dict:
    record = envelope["record"]
    qaoa = record["outputs"]["qaoa"]
    graph_record = record["outputs"]["graph"]
    graph = WeightedGraph(tuple(graph_record["sample_ids"]), np.asarray(graph_record["weights"], dtype=float))
    penalty = record["configuration"]["qaoa"]["penalty"]
    p = qaoa["circuit"]["p"]
    theta = np.asarray(qaoa["parameters"], dtype=float)
    noise = noise_from_record(record["configuration"]["execution"])

    objective = QAOAObjective(graph, penalty, p=p, noise=noise)
    exact = qaoa.get("exact_probability_expectation")
    recorded = exact["value"] if exact else qaoa["ideal_expected_cost"]
    simulated = objective.exact_expectation(theta)
    if abs(simulated - recorded) > TOLERANCE * max(1.0, abs(recorded)):
        raise SystemExit(f"{record['run_id']}: rebuilt circuit gives {simulated!r}, record says {recorded!r}")

    with qml.queuing.AnnotatedQueue() as queue:
        objective.circuit.apply(objective.circuit.gate_angles(theta), None if noise is None else noise.gate)
    operations = [[op.name, [int(w) for w in op.wires], [float(v) for v in op.parameters]] for op in queue.queue]
    return {"run_id": record["run_id"], "expectation": simulated, "operations": operations}


def main() -> None:
    runs = json.loads((FIXTURES / "runs.json").read_text())
    envelopes = runs if isinstance(runs, list) else list(runs.values())
    qaoa_runs = [e for e in envelopes if e["method"] == "qaoa" and (e["record"]["outputs"].get("qaoa") or {}).get("parameters")]
    reference = [check(e) for e in qaoa_runs]
    REFERENCE.write_text(json.dumps(reference, separators=(",", ":")) + "\n")
    for item in reference:
        print(f"{item['run_id']}: {len(item['operations'])} operations, expectation {item['expectation']:.12f} matches the record")


if __name__ == "__main__":
    main()
