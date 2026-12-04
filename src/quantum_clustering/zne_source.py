"""Rebuild a frozen-parameter ZNE source from one completed QAOA run record (#83).

Nothing is refitted or optimized: the graph is the record's own saved weights on its own sample IDs,
the objective constants and penalty come from its configuration, and the angles are the final ones
it sampled with. Every check names what is wrong (``SourceError.code``), so the API can say why a run
cannot be diagnosed. ``check_feasibility`` applies the simulator's qubit and gate limits before any
simulation is scheduled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .interfaces import WeightedGraph
from .noise import MAX_GATE_NOISE_QUBITS, ZNE_SCALES
from .objective import objective_configuration, to_ising
from .qaoa import QAOACircuit
from .run_records import validate_run_record
from .zne import ZNEConfig

CONFIG = "configs/zne_experiments.json"
# The saved record's exact ideal expectation must be reproduced by the rebuilt circuit to this precision.
RECONSTRUCTION_TOLERANCE = 1e-8


class SourceError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class FrozenSource:
    graph: WeightedGraph
    parameters: np.ndarray
    p: int
    penalty: float
    dataset: dict[str, Any]
    provenance: dict[str, Any]
    # The source's own exact ideal expectation, when it ran without noise (checked after rebuilding).
    ideal_expectation: float | None


def preset(project_root: str | Path) -> dict[str, Any]:
    """The bounded live diagnostic: seeds, total shots per repeat and limits from configs/zne_experiments.json."""
    data = json.loads((Path(project_root) / CONFIG).read_text(encoding="utf-8"))["diagnostic"]
    return {"seeds": list(data["seeds"]), "total_shots": data["total_shots"],
            "max_gates_per_circuit": data["max_gates_per_circuit"], "max_setup_seconds": data["max_setup_seconds"],
            "scales": list(ZNE_SCALES), "max_qubits": MAX_GATE_NOISE_QUBITS}


def config_for(project_root: str | Path, repeats: int) -> ZNEConfig:
    settings = preset(project_root)
    if not 1 <= repeats <= len(settings["seeds"]):
        raise SourceError("repeats_out_of_range", f"repeats must be from 1 to {len(settings['seeds'])}")
    return ZNEConfig(seeds=tuple(settings["seeds"][:repeats]), total_shots=settings["total_shots"],
                     max_gates_per_circuit=settings["max_gates_per_circuit"], max_setup_seconds=settings["max_setup_seconds"])


def frozen_source(record: dict[str, Any], *, origin: dict[str, Any]) -> FrozenSource:
    """Validate a run record as a ZNE source; ``origin`` says where it came from (server file or browser bundle)."""
    try:
        record = validate_run_record(json.loads(json.dumps(record)))
    except (TypeError, ValueError) as exc:
        raise SourceError("source_record_invalid", f"the source is not a valid run record: {exc}") from exc
    config, outputs = record["configuration"], record["outputs"]
    if (config.get("solver") or {}).get("name") != "qaoa" or not config.get("qaoa") or not outputs.get("qaoa"):
        raise SourceError("source_not_qaoa", "ZNE needs a QAOA run; this run used another method")
    if record["status"] != "completed":
        raise SourceError("source_not_completed", f"the source run is {record['status']}, not completed")
    qaoa = config["qaoa"]
    p, penalty = qaoa.get("p"), qaoa.get("penalty")
    if type(p) is not int or p < 1 or not isinstance(penalty, (int, float)) or not np.isfinite(penalty) or penalty < 0:
        raise SourceError("source_incomplete", "the source record has no valid QAOA depth and penalty")
    expected = objective_configuration(float(penalty))
    saved = config.get("objective") or {}
    if any(saved.get(key) != value for key, value in expected.items()):     # every constant that defines the cost
        raise SourceError("objective_mismatch", "the source's objective constants differ from this code's "
                          "similarity-cut + balance objective; its cost cannot be reproduced")
    parameters = outputs["qaoa"].get("parameters")
    if not isinstance(parameters, list) or len(parameters) != 2 * p or not np.isfinite(np.asarray(parameters, dtype=float)).all():
        raise SourceError("frozen_angles_missing", f"the source has no {2 * p} finite final angles to freeze")
    graph_out = outputs.get("graph") or {}
    ids = record.get("sample_ids") or []
    if graph_out.get("sample_ids") != ids:
        raise SourceError("graph_identity_mismatch", "the saved graph's sample IDs differ from the run's samples")
    if (record.get("dataset") or {}).get("selection", {}).get("labels_used") is not False:
        raise SourceError("source_incomplete", "the source does not record a label-free sample selection")
    try:
        graph = WeightedGraph(tuple(ids), np.asarray(graph_out.get("weights"), dtype=float), graph_out.get("construction") or {})
    except (TypeError, ValueError) as exc:
        raise SourceError("graph_invalid", f"the saved graph cannot be rebuilt: {exc}") from exc
    exact = outputs["qaoa"].get("exact_probability_expectation") or {}
    noise = (config.get("execution") or {}).get("noise")
    ideal = exact.get("value") if exact.get("distribution") == "ideal" and not noise else None
    provenance = {**origin, "run_id": record["run_id"], "record_sha256": sha256(json.dumps(record, sort_keys=True).encode()).hexdigest(),
                  "source_condition": "ideal" if not noise else "noisy (angles reused; noise in the diagnostic is its own)",
                  "optimizer": (config.get("optimizer") or {}).get("method"), "code": record.get("code")}
    dataset = {**(record.get("dataset") or {}), "sample_ids": list(ids)}
    return FrozenSource(graph, np.asarray(parameters, dtype=float), p, float(penalty), dataset, provenance,
                        None if ideal is None else float(ideal))


def check_feasibility(source: FrozenSource, config: ZNEConfig) -> dict[str, Any]:
    """Qubits and folded gate counts against the simulator limits; raises SourceError when over."""
    circuit = QAOACircuit(to_ising(source.graph, source.penalty), source.p)
    base = circuit.n + sum(3 if kind == "RZZ" else 1 for kind in circuit.gate_types)
    counts = {"qubits": circuit.n, "gates_per_scale": {str(scale): base * scale for scale in ZNE_SCALES},
              "max_qubits": MAX_GATE_NOISE_QUBITS, "max_gates_per_circuit": config.max_gates_per_circuit}
    if circuit.n > MAX_GATE_NOISE_QUBITS:
        raise SourceError("too_many_qubits", f"the run has {circuit.n} samples (qubits); the density-matrix simulator "
                          f"supports at most {MAX_GATE_NOISE_QUBITS}")
    if base * max(ZNE_SCALES) > config.max_gates_per_circuit:
        raise SourceError("too_many_gates", f"scale {max(ZNE_SCALES)} needs {base * max(ZNE_SCALES)} gates, above the "
                          f"limit of {config.max_gates_per_circuit}")
    return counts
