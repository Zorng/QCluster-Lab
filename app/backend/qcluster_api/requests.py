"""Validate a ``POST /runs`` body into run plans before anything is queued.

Every check the contract lists is made here, so a run only starts with settings the package
accepts: the package's own config classes are constructed now (their errors become 422s), and
the contract's limits are re-checked even though the UI checks them first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from quantum_clustering.graphs import GraphConfig
from quantum_clustering.interfaces import OptimizationBudget
from quantum_clustering.kmeans import KMeansConfig
from quantum_clustering.noise import GateNoise, QAOANoise, ReadoutError
from quantum_clustering.objective import EXACT_MAX_VERTICES
from quantum_clustering.optimizers import OptimizerConfig
from quantum_clustering.qaoa import QAOAConfig
from quantum_clustering.spectral import SpectralConfig

from .contract import OPTIMIZERS, QUANTUM_PCA_PRESET, QUANTUM_PCA_SELECTED_PRESET, REFERENCE_COLUMN, STUDY_ONLY

MAX_SEED = 2**32 - 1
MAX_COMPARE_RUNS = 12              # #78: methods x 2 representations, bounded so one submission stays small


class ApiError(Exception):
    """An error in the contract's one shape: {"error": {code, message, field, limit, value}}."""

    def __init__(self, status: int, code: str, message: str, *, field: str | None = None,
                 limit: Any = None, value: Any = None, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.field, self.limit, self.value, self.details = field, limit, value, details

    def body(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        for key in ("field", "limit", "value", "details"):
            if getattr(self, key) is not None:
                error[key] = getattr(self, key)
        return {"error": error}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")   # a misspelt field is an error, never silently ignored


class Subset(_Strict):
    n_samples: int
    seed: int = Field(ge=0, le=MAX_SEED)


class QuantumPca(_Strict):
    """The bounded live preset (#71). The measurement budget is the server's, not a request field."""
    preset: Literal["wdbc_full_feature_v1", "wdbc_selected_features_v1"]
    seed: int = Field(ge=0, le=MAX_SEED)


class Preprocessing(_Strict):
    scaling: Literal["zscore", "range"] | None = "zscore"
    pca_components: int | None = None
    # "quantum" runs measured PCA through the bounded preset in `quantum_pca` (#71); "compare" fits classical AND
    # measured PCA on the same full population and runs every method on both (#78).
    pca_method: Literal["classical", "quantum", "compare"] = "classical"
    quantum_pca: QuantumPca | None = None


class Graph(_Strict):
    kind: Literal["full_rbf", "knn_rbf"] = "full_rbf"
    sigma: float | Literal["median_pairwise_distance"] = "median_pairwise_distance"
    n_neighbors: int | None = None
    symmetrization: Literal["union", "mutual"] | None = None


class KMeansSettings(_Strict):
    n_init: int = Field(10, ge=1)
    random_state: int = Field(42, ge=0, le=MAX_SEED)


class QAOASettings(_Strict):
    p: int = Field(1, ge=1)
    penalty: float = Field(1.0, ge=0)
    optimization_shots: int = Field(0, ge=0)
    final_shots: int = Field(1024, ge=1)
    seed: int = Field(1234, ge=0, le=MAX_SEED)


class Optimizer(_Strict):
    method: Literal["cobyla", "spsa", "adam"]
    seed: int = Field(42, ge=0, le=MAX_SEED)


class Budget(_Strict):
    max_objective_evaluations: int = Field(ge=1)
    max_shots: int = Field(ge=0)


class NoiseChoice(_Strict):
    gate: bool = False
    readout: bool = False


class MethodEntry(_Strict):
    method: Literal["kmeans", "spectral", "qaoa"]
    config: dict[str, Any] | None = None
    graph: Graph | None = None
    optimizer: Optimizer | None = None
    budget: Budget | None = None
    initial_parameters: list[float] | None = None
    parameters: list[float] | None = None
    noise: NoiseChoice | None = None
    parameter_source_run_id: str | None = None
    # ZNE is submitted through the diagnostic route, not a clustering method.
    mitigation: Literal["none", "zne"] | None = None


class Evaluation(_Strict):
    metrics: list[Literal["silhouette", "ari"]] = ["silhouette", "ari"]
    space: Literal["zscore_original_features"] = "zscore_original_features"


class SourceBundle(_Strict):
    """#83: the browser's saved result bundle (#76), when the server no longer holds the source run."""
    text: str = Field(max_length=25_000_000)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ZneRequest(_Strict):
    """#83: a frozen-parameter ZNE diagnostic of one completed QAOA run. Never a filesystem path."""
    source_run_id: str = Field(pattern=r"^run-[0-9a-f]{32}$")
    source_bundle: SourceBundle | None = None
    repeats: int = Field(30, ge=1, le=30)


@dataclass
class DiagnosticPlan:
    """One queued ZNE diagnostic: the validated source, the preset config and the server's gate noise."""
    source: Any
    config: Any
    gate_noise: dict[str, Any]
    feasibility: dict[str, Any]
    methods: list[MethodPlan] = field(default_factory=list)


class SubmitRequest(_Strict):
    dataset_id: str
    subset: Subset
    features: list[str] | None = None
    preprocessing: Preprocessing = Preprocessing()
    methods: list[MethodEntry] = Field(min_length=1)
    evaluation: Evaluation = Evaluation()


@dataclass
class MethodPlan:
    """One run: the method, its package config objects, and its reserved run ID."""

    method: str
    kwargs: dict[str, Any]
    noise_condition: str | None = None        # QAOA only: ideal / gate / readout / gate_and_readout
    run_id: str = ""
    representation: str | None = None         # #78 paired runs: "classical" or "quantum" PCA branch
    id_prefix: str = "run"                    # #83: diagnostics are "zne-<hex>", never mistaken for runs
    job_fields: dict[str, Any] = field(default_factory=dict)   # extra job-table fields (e.g. source_run_id)


@dataclass
class RunPlan:
    dataset_id: str
    n_samples: int
    subset_seed: int
    features: list[str]
    scaling: str | None
    pca_components: int | None
    metrics: list[str]
    methods: list[MethodPlan] = field(default_factory=list)
    # Quantum-assisted PCA (#71): the preset's settings; None for classical preprocessing.
    quantum_pca: dict[str, Any] | None = None
    # #78: run every method on classical AND quantum-assisted PCA fitted on the same full population.
    compare: bool = False
    # Shared by the runs of one submission: the measured fit is made once, then reused (jobs.py).
    shared: dict[str, Any] = field(default_factory=dict)


def _limit(condition: bool, message: str, field_: str, limit: Any, value: Any) -> None:
    if condition:
        raise ApiError(422, "limit_exceeded", message, field=field_, limit=limit, value=value)


def _package(factory, field_: str):
    """Build a package config; its own ValueError/TypeError becomes a 422 naming the field."""
    try:
        return factory()
    except (TypeError, ValueError) as exc:
        raise ApiError(422, "invalid_field", f"{field_}: {exc}", field=field_) from exc


def _settings(model: type[BaseModel], data: dict[str, Any] | None, field_: str):
    """Validate a free-form ``config`` object with its schema; errors name the exact field."""
    try:
        return model(**(data or {}))
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join([field_, *map(str, first["loc"])])
        raise ApiError(422, "invalid_field", f"{where}: {first['msg']}", field=where) from exc


def _graph(entry: MethodEntry, n: int, index: int) -> GraphConfig:
    g = entry.graph or Graph()
    where = f"methods[{index}].graph"
    if g.kind == "knn_rbf":
        if g.n_neighbors is None or g.symmetrization is None:
            raise ApiError(422, "invalid_field", "k-NN graphs need n_neighbors and symmetrization", field=where)
        _limit(not 1 <= g.n_neighbors < n, f"k-NN needs 1 <= neighbours < samples ({n})",
               f"{where}.n_neighbors", n - 1, g.n_neighbors)
    return _package(lambda: GraphConfig(kind=g.kind, sigma=g.sigma, n_neighbors=g.n_neighbors if g.kind == "knn_rbf" else None,
                                        symmetrization=g.symmetrization if g.kind == "knn_rbf" else None), where)


def _qaoa(entry: MethodEntry, n: int, index: int, noise_models: dict[str, Any]) -> MethodPlan:
    where = f"methods[{index}]"
    _limit(n > EXACT_MAX_VERTICES, f"QAOA needs at most {EXACT_MAX_VERTICES} samples (one qubit per sample)",
           "subset.n_samples", EXACT_MAX_VERTICES, n)
    settings = _settings(QAOASettings, entry.config, f"{where}.config")
    config = _package(lambda: QAOAConfig(p=settings.p, penalty=settings.penalty, optimization_shots=settings.optimization_shots,
                                         final_shots=settings.final_shots, seed=settings.seed), f"{where}.config")
    kwargs: dict[str, Any] = {"config": config, "graph_config": _graph(entry, n, index)}
    noisy = entry.noise is not None and (entry.noise.gate or entry.noise.readout)
    if entry.parameters is not None:
        if entry.optimizer or entry.budget or entry.initial_parameters is not None:
            raise ApiError(422, "invalid_field", "Send either parameters (fixed angles) or optimizer, budget and "
                           "initial_parameters, not both", field=f"{where}.parameters")
        if len(entry.parameters) != 2 * config.p or not np.isfinite(entry.parameters).all():
            raise ApiError(422, "invalid_field", f"parameters needs {2 * config.p} finite angles (γ and β per layer)",
                           field=f"{where}.parameters", value=len(entry.parameters))
        kwargs["parameters"] = np.array(entry.parameters, dtype=float)
        kwargs["parameter_source_run_id"] = entry.parameter_source_run_id
    else:
        if entry.noise is not None and entry.noise.gate:     # readout noise may be trained (#55); gate noise may not
            raise ApiError(422, "noise_requires_frozen_angles",
                           "Gate noise runs at fixed angles; send parameters, not an optimizer", field=f"{where}.parameters")
        if entry.optimizer is None or entry.budget is None or entry.initial_parameters is None:
            raise ApiError(422, "invalid_field", "An optimized QAOA run needs optimizer, budget and initial_parameters "
                           "(or send parameters for fixed angles)", field=where)
        if len(entry.initial_parameters) != 2 * config.p:
            raise ApiError(422, "invalid_field", f"initial_parameters needs {2 * config.p} angles",
                           field=f"{where}.initial_parameters", value=len(entry.initial_parameters))
        if entry.parameter_source_run_id is not None:
            raise ApiError(422, "invalid_field", "parameter_source_run_id applies to fixed angles only",
                           field=f"{where}.parameter_source_run_id")
        kwargs["optimizer"] = _package(lambda: OptimizerConfig(entry.optimizer.method, seed=entry.optimizer.seed), f"{where}.optimizer")
        kwargs["budget"] = _package(lambda: OptimizationBudget(entry.budget.max_objective_evaluations, entry.budget.max_shots),
                                    f"{where}.budget")
        kwargs["initial_parameters"] = np.array(entry.initial_parameters, dtype=float)

    condition = "ideal"
    if noisy:
        gate_on, readout_on = entry.noise.gate, entry.noise.readout
        condition = "gate_and_readout" if gate_on and readout_on else "gate" if gate_on else "readout"
        if gate_on:
            _limit(n > noise_models["max_gate_noise_qubits"],
                   f"Gate noise supports at most {noise_models['max_gate_noise_qubits']} samples (density-matrix simulation)",
                   "subset.n_samples", noise_models["max_gate_noise_qubits"], n)
        wires = noise_models["readout_wires"]
        if readout_on:
            _limit(n > len(wires), f"Readout noise supports at most {len(wires)} samples (one calibration row per wire)",
                   "subset.n_samples", len(wires), n)
        kwargs["noise"] = _package(lambda: QAOANoise(
            gate=GateNoise(**noise_models["gate"]) if gate_on else None,
            readout=tuple(ReadoutError(**row) for row in wires[:n]) if readout_on else (),
            readout_source=noise_models["readout_source"] if readout_on else None), f"{where}.noise")
    return MethodPlan("qaoa", kwargs, noise_condition=condition)


def refuse_study_only(body: SubmitRequest) -> None:
    """Operations that exist only as saved notebook studies are never run here, whatever the data (501)."""
    for index, entry in enumerate(body.methods):
        if entry.mitigation == "zne":
            raise ApiError(501, "capability_study_only", STUDY_ONLY["zne"], field=f"methods[{index}].mitigation")


def _quantum_pca(body: SubmitRequest, features: list[str], *, n_rows: int, total_features: int,
                 constant_features: tuple[str, ...], preset: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate the requested preset before reserving any jobs."""
    p = body.preprocessing
    if p.pca_method not in ("quantum", "compare"):
        if p.quantum_pca is not None:
            raise ApiError(422, "invalid_field", "quantum_pca applies only with pca_method \"quantum\" or \"compare\"",
                           field="preprocessing.quantum_pca")
        return None
    if preset is None:
        raise ApiError(501, "capability_planned", "Quantum-assisted PCA is not configured on this server",
                       field="preprocessing.pca_method")
    if p.quantum_pca is None:
        raise ApiError(422, "invalid_field", f"Quantum-assisted PCA needs quantum_pca: {{\"preset\": \"{QUANTUM_PCA_PRESET}\", \"seed\": …}}",
                       field="preprocessing.quantum_pca")
    preset_id = p.quantum_pca.preset
    if body.dataset_id != preset["dataset"]:
        raise ApiError(422, "invalid_field", f"The {preset_id} preset runs on {preset['dataset']} only",
                       field="dataset_id", value=body.dataset_id)
    if preset_id == QUANTUM_PCA_PRESET and len(features) != total_features:
        raise ApiError(422, "invalid_field", f"The {preset_id} preset fits all {total_features} features; "
                       "omit features or select them all", field="features", value=len(features))
    if p.scaling != preset["scaling"]:
        raise ApiError(422, "invalid_field", f"The {preset_id} preset uses {preset['scaling']} scaling",
                       field="preprocessing.scaling", value=p.scaling)
    allowed = preset["components"]
    if preset_id == QUANTUM_PCA_SELECTED_PRESET:
        effective = len(set(features).difference(constant_features))
        _limit(effective < 2, "Select at least 2 nonconstant features for measured PCA", "features", {"min": 2}, effective)
        allowed = list(range(1, min(max(allowed), effective - 1, n_rows - 1) + 1))
        _limit(p.pca_components not in allowed,
               f"Retained components must be fewer than the {effective} nonconstant features and within {allowed}",
               "preprocessing.pca_components", allowed, p.pca_components)
    elif p.pca_components not in allowed:
        raise ApiError(422, "limit_exceeded", f"Quantum-assisted PCA keeps {' or '.join(map(str, allowed))} "
                       f"components. You selected {p.pca_components}.", field="preprocessing.pca_components",
                       limit=allowed, value=p.pca_components)
    return {**preset, "preset": preset_id, "seed": p.quantum_pca.seed}


def plan_runs(body: SubmitRequest, *, dataset_features: list[str], n_rows: int,
              noise_models: dict[str, Any], quantum_pca_preset: dict[str, Any] | None = None,
              constant_features: tuple[str, ...] = ()) -> RunPlan:
    """Check a validated body against the dataset and the contract's limits; return the runs to queue."""
    refuse_study_only(body)
    n = body.subset.n_samples
    _limit(not 2 <= n <= n_rows, f"Subset size must be between 2 and {n_rows}", "subset.n_samples", n_rows, n)
    features = body.features if body.features is not None else list(dataset_features)
    if REFERENCE_COLUMN in features:
        raise ApiError(422, "reference_column_as_feature",
                       f"'{REFERENCE_COLUMN}' is reference data for evaluation only, never a feature", field="features")
    unknown = [f for f in features if f not in dataset_features]
    if unknown:
        raise ApiError(422, "unknown_feature", f"Unknown feature(s): {', '.join(unknown)}", field="features", value=unknown)
    if not features or len(set(features)) != len(features):
        raise ApiError(422, "invalid_field", "Select at least one feature, each once", field="features")
    features = [f for f in dataset_features if f in features]        # source order, as the loader gives it
    quantum = _quantum_pca(body, features, n_rows=n_rows, total_features=len(dataset_features),
                           constant_features=constant_features, preset=quantum_pca_preset)
    k = body.preprocessing.pca_components
    if k is not None and quantum is None:     # a quantum fit uses every row, not the subset, so k ≤ n−1 is moot
        limit = min(n - 1, len(features))
        _limit(not 1 <= k <= limit, f"PCA components must be between 1 and {limit} (samples − 1 and features)",
               "preprocessing.pca_components", limit, k)

    metrics = body.evaluation.metrics
    if "ari" in metrics and "silhouette" not in metrics:
        raise ApiError(422, "invalid_field", "ARI is scored in the shared evaluation space, where the package always "
                       "reports Silhouette too: keep Silhouette selected, or deselect both", field="evaluation.metrics")
    plan = RunPlan(body.dataset_id, n, body.subset.seed, features, body.preprocessing.scaling, k,
                   list(dict.fromkeys(body.evaluation.metrics)), quantum_pca=quantum,
                   compare=body.preprocessing.pca_method == "compare")
    for index, entry in enumerate(body.methods):
        where = f"methods[{index}]"
        if entry.method != "qaoa" and (entry.noise or entry.parameters is not None or entry.optimizer or entry.budget
                                       or entry.initial_parameters is not None or entry.parameter_source_run_id):
            raise ApiError(422, "invalid_field", f"{entry.method} takes no QAOA settings", field=where)
        if entry.method == "kmeans":
            if entry.graph is not None:
                raise ApiError(422, "invalid_field", "K-Means takes no graph", field=f"{where}.graph")
            s = _settings(KMeansSettings, entry.config, f"{where}.config")
            config = _package(lambda: KMeansConfig(n_init=s.n_init, random_state=s.random_state), f"{where}.config")
            plan.methods.append(MethodPlan("kmeans", {"config": config}))
        elif entry.method == "spectral":
            if entry.config:
                raise ApiError(422, "invalid_field", "Spectral settings are the graph and the shared K-Means defaults",
                               field=f"{where}.config")
            plan.methods.append(MethodPlan("spectral", {"graph_config": _graph(entry, n, index),
                                                        "config": SpectralConfig()}))
        else:
            plan.methods.append(_qaoa(entry, n, index, noise_models))
    if plan.compare:
        # Every method on both representations, classical first; the same settings objects (seeds,
        # budgets, graph policy) for both branches, so only the representation differs.
        single = plan.methods
        plan.methods = [MethodPlan(m.method, dict(m.kwargs), m.noise_condition, representation=branch)
                        for branch in ("classical", "quantum") for m in single]
        _limit(len(plan.methods) > MAX_COMPARE_RUNS, f"A PCA comparison runs every method twice; at most {MAX_COMPARE_RUNS} runs",
               "methods", MAX_COMPARE_RUNS // 2, len(single))
    return plan
