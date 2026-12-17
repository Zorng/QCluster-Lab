"""Frozen-parameter, gate-only ZNE diagnostics for the QAOA expected cost."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
import pennylane as qml

from .interfaces import ResourceUsage, WeightedGraph
from .noise import GATE_NOISE_BASIS, MAX_GATE_NOISE_QUBITS, ZNE_SCALES, GateNoise, QAOANoise
from .objective import objective_configuration, to_ising
from .qaoa import QAOACircuit
from .run_records import code_provenance, software_versions

ZNE_INTERCEPT_WEIGHTS = (13 / 12, 1 / 3, -5 / 12)
_TOLERANCE = 1e-10


@dataclass(frozen=True)
class ZNEConfig:
    seeds: tuple[int, ...]
    total_shots: int = 3072
    max_gates_per_circuit: int = 600
    max_setup_seconds: float = 30.0

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("seeds must be a nonempty collection of unsigned 32-bit integers")
        if len(seeds) != len(set(seeds)):
            raise ValueError("seeds must be unique")
        object.__setattr__(self, "seeds", seeds)
        if type(self.total_shots) is not int or self.total_shots < 3 or self.total_shots % 3:
            raise ValueError("total_shots must be a positive multiple of three")
        if type(self.max_gates_per_circuit) is not int or self.max_gates_per_circuit < 1:
            raise ValueError("max_gates_per_circuit must be a positive integer")
        if not isfinite(self.max_setup_seconds) or self.max_setup_seconds <= 0:
            raise ValueError("max_setup_seconds must be positive and finite")


def _tape(circuit, angles, scale, gate_noise=None):
    with qml.tape.QuantumTape() as tape:
        circuit.apply(angles, gate_noise, fold_scale=scale)
        qml.probs(wires=range(circuit.n))
    return tape


def _base_gate_count(circuit):
    """Count Hadamards and rotations after each RZZ becomes CNOT-RZ-CNOT."""
    return circuit.n + sum(3 if kind == "RZZ" else 1 for kind in circuit.gate_types)


def _unitary_errors(circuit, angles):
    """Compare all folded fixture matrices with the logical QAOA matrix."""
    wires = range(circuit.n)
    reference = qml.matrix(_tape(circuit, angles, None), wire_order=wires)
    errors = {}
    for scale in ZNE_SCALES:
        matrix = qml.matrix(_tape(circuit, angles, scale), wire_order=wires)
        phase = np.vdot(reference, matrix)
        if abs(phase) == 0:
            raise ValueError(f"scale {scale} has zero overlap with the ideal unitary")
        errors[str(scale)] = float(np.max(np.abs(matrix - (phase / abs(phase)) * reference)))
    return errors


def _signature(operation):
    return operation.name, tuple(operation.wires), tuple(float(value) for value in operation.data)


def _simulate(circuit, angles, scale, gate_noise, row):
    """Check and execute the same device-preprocessed tape, without optimizer transforms."""
    backend = "default.qubit" if gate_noise is None else "default.mixed"
    device = qml.device(backend, wires=circuit.n)
    tape = _tape(circuit, angles, scale, gate_noise)
    program, execution_config = device.preprocess()
    executed, postprocess = program((tape,))
    if len(executed) != 1 or [_signature(op) for op in executed[0].operations] != [
        _signature(op) for op in tape.operations
    ]:
        raise RuntimeError("device preprocessing changed the executed gate or noise sequence")
    counts = Counter(op.name for op in executed[0].operations)
    row["gates"] = {name: counts[name] for name in GATE_NOISE_BASIS}
    row["depolarizing_channels"] = counts["DepolarizingChannel"]
    if sum(row["gates"].values()) != row["planned_gates"]:
        raise RuntimeError("executed gate count differs from the requested fold scale")
    row["circuit_execution_attempts"] = 1
    probabilities = np.asarray(postprocess(device.execute(executed, execution_config))[0], dtype=float)
    row["circuit_executions"] = 1
    if (probabilities.shape != (2**circuit.n,) or not np.isfinite(probabilities).all()
            or np.any(probabilities < -_TOLERANCE) or not np.isclose(probabilities.sum(), 1, rtol=0, atol=_TOLERANCE)):
        raise ValueError("simulator returned an invalid probability vector")
    # Clean up numerical roundoff in simulator probabilities before drawing outcomes.
    probabilities = np.maximum(probabilities, 0)
    return probabilities / probabilities.sum()


def _draw_cost(probabilities, costs, shots, seed):
    indices = np.random.default_rng(seed).choice(len(costs), size=shots, p=probabilities)
    return float(costs[indices].mean())


def _repeat(seed, probabilities, costs, total_shots):
    samples = []
    arms = [("Unmitigated", 1, total_shots)]
    arms += [("ZNE", scale, total_shots // len(ZNE_SCALES)) for scale in ZNE_SCALES]
    for (method, scale, shots), stream in zip(arms, np.random.SeedSequence(seed).spawn(len(arms))):
        started = perf_counter()
        child_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
        row = {"method": method, "scale": scale, "child_seed": child_seed, "planned_shots": shots, "shots": 0,
               "estimate": None, "status": "skipped", "reason": "scale probability vector unavailable"}
        if scale in probabilities:
            try:
                row["estimate"] = _draw_cost(probabilities[scale], costs, shots, child_seed)
                row.update(shots=shots, status="completed", reason=None)
            except Exception as exc:
                row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        row["seconds"] = perf_counter() - started
        samples.append(row)

    started = perf_counter()
    zne = samples[1:]
    estimate = None
    fit_seconds = 0.0
    failures = [f"scale {row['scale']}: {row['reason']}" for row in zne if row["status"] != "completed"]
    if failures:
        for row in zne:
            if row["status"] == "completed":
                row.update(status="discarded", reason="incomplete three-scale estimate")
    else:
        estimate = float(np.dot(ZNE_INTERCEPT_WEIGHTS, [row["estimate"] for row in zne]))
        fit_seconds = perf_counter() - started
    return {"seed": seed, "samples": samples, "unmitigated": samples[0]["estimate"], "zne": estimate,
            "unmitigated_reason": samples[0]["reason"], "zne_reason": "; ".join(failures) or None,
            "fit_seconds": fit_seconds}


def _summary(repeats, exact):
    paired = [row for row in repeats if exact is not None and row["unmitigated"] is not None and row["zne"] is not None]
    summary = []
    for key, name in (("unmitigated", "Unmitigated"), ("zne", "ZNE")):
        estimates = np.array([row[key] for row in paired])
        errors = estimates - exact if paired else estimates
        completed = sum(row[key] is not None for row in repeats)
        summary.append({"method": name, "completed": completed,
                        "incomplete": len(repeats) - completed, "paired": len(paired),
                        "shots": sum(sample["shots"] for row in repeats for sample in row["samples"]
                                     if sample["method"] == name),
                        "bias": float(errors.mean()) if paired else None,
                        "variance": float(estimates.var(ddof=1)) if len(paired) > 1 else None,
                        "mae": float(np.abs(errors).mean()) if paired else None,
                        "rmse": float(np.sqrt(np.mean(errors**2))) if paired else None})
    return summary


def run_zne_diagnostic(graph: WeightedGraph, parameters, *, p: int, penalty: float, gate_noise: GateNoise,
                       config: ZNEConfig, dataset: dict[str, Any], project_root: str | Path,
                       parameter_source: dict[str, Any]) -> dict[str, Any]:
    """Run a standalone diagnostic linked to a frozen parameter source.

    Four analytic simulator executions provide the exact reference and scale
    distributions. Repeats draw independent finite-shot batches from those distributions.
    """
    started = perf_counter()
    if not isinstance(gate_noise, GateNoise):
        raise TypeError("the ZNE diagnostic requires a GateNoise model")
    noise = QAOANoise(gate=gate_noise)
    theta = np.asarray(parameters, dtype=float)
    circuit = QAOACircuit(to_ising(graph, penalty), p)
    angles = circuit.gate_angles(theta)
    qubits = circuit.n
    base_gates = _base_gate_count(circuit)
    feasibility = None
    if qubits > MAX_GATE_NOISE_QUBITS:
        feasibility = f"density-matrix simulator is limited to {MAX_GATE_NOISE_QUBITS} qubits"
    elif base_gates * max(ZNE_SCALES) > config.max_gates_per_circuit:
        feasibility = f"scale 5 requires {base_gates * max(ZNE_SCALES)} gates, above the configured gate limit"

    setup = []
    probabilities = {}
    exact = None
    errors = {}
    costs = circuit.hamiltonian.diagonal() if feasibility is None else np.array([])
    if feasibility is None and qubits <= 4:
        try:
            errors = _unitary_errors(circuit, angles)
            if max(errors.values()) > _TOLERANCE:
                raise RuntimeError("folded unitary differs from the original QAOA unitary")
        except Exception as exc:
            feasibility = f"unitary check failed: {type(exc).__name__}: {exc}"
    stages = [("exact_ideal", 1, None)] + [("noisy", scale, gate_noise) for scale in ZNE_SCALES]
    for name, scale, model in stages:
        row = {"condition": name, "scale": scale, "planned_gates": scale * base_gates,
               "backend": "default.qubit" if model is None else "default.mixed", "gates": None,
               "depolarizing_channels": None, "seconds": None, "circuit_execution_attempts": 0,
               "circuit_executions": 0, "status": "skipped", "reason": feasibility, "expectation": None}
        setup.append(row)
        if feasibility is not None:
            continue
        stage_started = perf_counter()
        try:
            distribution = _simulate(circuit, angles, scale, model, row)
            expectation = float(distribution @ costs)
            row.update(status="completed", expectation=expectation)
            if model is None:
                exact = expectation
            else:
                probabilities[scale] = distribution
        except Exception as exc:
            row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        row["seconds"] = perf_counter() - stage_started
        if perf_counter() - started > config.max_setup_seconds and (name != "noisy" or scale != ZNE_SCALES[-1]):
            feasibility = "setup time limit reached between circuit stages"

    setup_seconds = perf_counter() - started
    repeats = [_repeat(seed, probabilities, costs, config.total_shots) for seed in config.seeds]
    summary = _summary(repeats, exact)
    shots = sum(row["shots"] for repeat in repeats for row in repeat["samples"])
    execution_attempts = sum(row["circuit_execution_attempts"] for row in setup)
    executions = sum(row["circuit_executions"] for row in setup)
    usage = asdict(ResourceUsage(circuit_executions=executions, shots=shots))
    all_paired = summary[0]["paired"] == len(config.seeds)
    errors_seen = [row["reason"] for row in setup if row["reason"]]
    if not all_paired and not errors_seen:
        errors_seen = [reason for repeat in repeats for reason in (repeat["unmitigated_reason"], repeat["zne_reason"])
                       if reason]
    diagnostic_seconds = perf_counter() - started
    return {"schema_version": 1, "kind": "qaoa_zne_diagnostic", "run_id": f"zne-{uuid4().hex}",
            "status": "completed" if all_paired else ("partial" if summary[0]["paired"] else "failed"),
            "failure_reason": "; ".join(dict.fromkeys(errors_seen)) or None,
            "dataset": dataset, "sample_ids": list(graph.sample_ids),
            "code": code_provenance(project_root), "versions": software_versions(),
            "configuration": {**asdict(config), "seeds": list(config.seeds), "noise": noise.to_dict(),
                              "objective": objective_configuration(penalty), "depth": circuit.p,
                              "parameter_names": list(circuit.parameter_names), "frozen_parameters": theta.tolist(),
                              "parameter_source": parameter_source, "graph": graph.construction,
                              "graph_weights": graph.weights.tolist(), "scales": list(ZNE_SCALES),
                              "intercept_weights": list(ZNE_INTERCEPT_WEIGHTS), "fit": "unweighted_linear_intercept"},
            "resources": {"diagnostic": usage, "circuit_execution_attempts": execution_attempts},
            "timing": {"boundary": "frozen_qaoa_expectation_diagnostic_v1", "setup_seconds": setup_seconds,
                       "diagnostic_seconds": diagnostic_seconds},
            "outputs": {"fixture_unitary_max_errors": errors, "exact_ideal_expectation": exact,
                        "circuit_stages": setup, "repeats": repeats, "summary": summary}}
