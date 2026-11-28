# Shared pipeline interfaces and fixtures

This is the proposed v1 contract for [Issue #10](https://github.com/Zorng/QCluster-Lab/issues/10)
and the record handoff to [Issue #11](https://github.com/Zorng/QCluster-Lab/issues/11).
It reuses the merged data, scaling, and classical PCA interfaces from issues #1–#3.
It is ready for component review; it does not claim agreement on graph settings,
the final clustering objective, noise probabilities, or experimental budgets.

The implementation is in `src/quantum_clustering/interfaces.py`; reusable synthetic
examples are in `src/quantum_clustering/fixtures.py`. They depend only on the existing
NumPy package. They do not implement a graph-building algorithm, clustering solver,
quantum circuit, production optimizer, metric, experiment runner, or web service.

## Samples and representations

Use the existing `FeatureData(sample_ids, feature_names, X)` from `data.py` for raw,
scaled, and PCA representations. Do not create a competing sample container.

| Field | Contract |
|---|---|
| `sample_ids` | Ordered, unique, nonempty strings; row `i` always refers to this ID. IDs are metadata, not numeric features. |
| `feature_names` | Ordered, unique, nonempty strings identifying the matrix columns. Raw WDBC has 30; scaling may drop constants; PCA returns `PC1` through `PCk`. |
| `X` | Finite, nonempty numeric matrix of shape `(n_samples, n_features)`. The boundary validator returns an independent float64 copy. |
| Evaluation labels | Existing `EvaluationLabels`, aligned with `labels.for_ids(sample_ids)` only for evaluation; never passed to graph builders, solvers, or optimizers. |

`validate_representation(data, expected_ids=...)` checks the existing schema and
rejects changed row order. Feature ordering is representation-specific; consumers
must not infer it from an unordered set or silently reorder it. Existing fitted
scalers and PCA objects already check their input feature order. Their `to_dict()`
records belong in the run configuration, including fitting IDs and retained/dropped
features. Record the chosen representation separately from the shared scaled
original features used for headline Silhouette. A PCA component is a feature, not
a new observation or a reduction in the number of assignment vertices.

Fitting population is a configuration choice. Current notebooks demonstrate full
unlabeled-data fitting followed by subset selection; this is not a mandatory
protocol or a held-out classification design. Preserve selected IDs, source
checksum, selection seed, and fitting-population records.

## Graph handoff

`GraphBuilder(representation) -> WeightedGraph` is a Python callable protocol.
`validate_graph_output(graph, representation.sample_ids)` checks the boundary.

- `weights` has shape `(n, n)`, with `n >= 2`; its rows and columns follow exactly
  `sample_ids`. It stores finite nonnegative **similarities**, not distances.
- The graph is undirected, exactly symmetric, and has an exactly zero diagonal.
  Builders must make any symmetrization decision explicitly; the container does
  not repair asymmetric, negative, or nonfinite input.
- Zero means no edge. Both symmetric matrix entries store an undirected edge;
  an objective sums each edge once, using `i < j`.
- Empty edge sets, disconnected graphs, and isolated vertices are representable.
  Their suitability and any rejection policy belong to the declared solver task;
  do not quietly add edges or drop samples.
- The constructor copies the matrix and marks the copy read-only. `construction`
  is copied JSON-compatible metadata: record the builder/version, representation,
  kernel/bandwidth or neighbor rules, sparsification, and symmetrization as applicable.

The dense matrix is a small-instance contract, not a scalable sparse-graph API.
The fixture graph is fixed by hand; it is not an RBF or nearest-neighbor result.

## Objective and optimizer handoff

`ObjectiveSpec` identifies a raw objective, its `direction`, the ordered
`parameter_names`, and JSON-compatible `configuration`. Include all penalty
weights, constants, and task settings in that configuration when implementing a
real objective. The graph alone does not determine the objective.

Optimizers minimize `loss`. `spec.to_loss(raw_value)` returns the raw value for
minimization or its negative for maximization. V1 introduces no hidden offset or
normalization. A future conversion must be explicit in both configuration and
reporting. Preserve raw cost units and constant terms for comparisons; an
expected cost and the cost of a selected partition are distinct quantities.

The report's current candidate is a similarity cut with a soft group-size penalty.
Its penalty strength is not fixed here, and a soft penalty does not guarantee two
nonempty groups. Do not silently substitute distance-weighted MaxCut or normalized
cut. Defining the mathematical cost and QUBO/Ising implementation belongs to the
clustering/QAOA component, not these fixtures.

`ObjectiveCallback(parameters) -> ObjectiveEvaluation(raw_value, loss, resources)`:

- Parameters are a finite float64-compatible vector of shape `(d,)` in the exact
  declared order. `spec.validate_parameters` validates and copies it. QAOA adapters
  must declare angle ordering rather than infer it from array shape.
- Values are finite scalars. The callback must use the declared raw-to-loss mapping.
  It receives no diagnosis labels or clustering quality metrics.
- Resources are the **increment for that request**, including work actually
  consumed. `ObjectiveFailure(message, resources)` carries a known increment when
  a request fails after execution. Retain it in optimizer and run totals.
- This is a value interface. It does not make a Python float/dataclass return
  automatically differentiable. Adam adapters must declare their backend gradient
  method, count its executions, and use the same cost convention.

`Optimizer(objective, initial_parameters, *, spec, budget) -> OptimizerResult`
defines an adapter boundary, not a particular optimization implementation.
`OptimizationBudget` caps charged objective estimates and total shots; check the
remaining budget before starting a complete perturbation pair or gradient/update.
Calibration, derivative estimates, monitoring, and restarts are charged. The
optimizer adapter owns this enforcement; the protocol alone does not implement it.

`OptimizerResult` includes parameter names, returned parameters or `None`, loss or
`None`, completion/failure status, a required termination reason, and total usage.
Budget exhaustion can be `completed` with its explicit termination reason; it is
not a claim of convergence. Use `failed` for execution errors and retain the last
completed parameters if available. A reported loss must refer to the returned
parameters. If only a pre-update cost was measured, record final loss as `None`
rather than attach that cost to a different vector or request a free measurement.

`ResourceUsage` separates:

| Counter | Unit |
|---|---|
| `objective_evaluations` | Charged base-cost expectation estimates, including each derivative setting; not top-level Python optimizer calls. |
| `circuit_executions` | Actual measurement-circuit executions after grouping, shifts, batching expansion, and compilation. |
| `shots` | Total measured samples across those executions; zero for genuinely exact/classical calculations. |
| `gradient_evaluations` | Complete gradient requests, reported in addition to their underlying estimates/circuits/shots. |

Add increments with `ResourceUsage + ResourceUsage`; do not count a derivative
request again as an extra objective estimate after already counting its settings.
Do not equate two objective estimates with two shots or assume a full shared-angle
QAOA gradient requires only two circuits per logical parameter. Unknown usage is
not zero; a runner must mark unavailable counters explicitly in a failed/partial
record if instrumentation cannot provide them.

## Solver outputs and validity

`Solver(graph) -> SolverResult` is the solver adapter contract. For a QAOA adapter,
the callable may capture its objective, optimizer, budget, and execution settings;
it still receives no evaluation labels.

`FeatureSolver(representation) -> SolverResult` is the corresponding contract for
feature-based baselines such as direct K-means. They do not need a graph or the
QAOA objective. Both solver types return the same ordered partition structure and
use the same validity boundary, allowing common final evaluation.

`SolverResult` stores ordered IDs, predicted integer labels or `None`, requested
cluster count, execution status, reason, and an optional raw assignment cost.
The initial task requests two nonempty groups. More generally, `n_clusters` must
be between two and `n`, and `valid` requires that many observed groups after a
completed execution. Cluster integers are arbitrary nonnegative names; swapping
them does not invalidate a partition.

`validate_solver_output(result, expected_ids, n_clusters=2)` rejects row/order or
task mismatches. Malformed shapes, invalid numeric types, and missing explanations
raise `ValueError`; a runner should retain those exceptions as failed attempts.
A well-formed one-group candidate is retained with `valid=False` and an explicit
reason. Execution failures use `status="failed"`, a reason, and optional partial
labels. They must not be replaced with invented feasible assignments.

For binary QAOA decoding, assignment entry `i` corresponds to graph vertex `i` and
`sample_ids[i]`. A canonical displayed string `0011` means those bits in that
order; a backend adapter must explicitly convert its wire/bit/string ordering.
Do not assume every backend uses that display order. Record the decoding/selection
policy and final-sampling budget; evaluation labels never select a bitstring.

Task validity and metric availability are separate. Two observations in two groups
can be a valid requested partition while Silhouette is undefined. Score metrics
only when their own conditions hold; retain null values and reasons otherwise.

## Proposed run-record v1 for Issue #11

`RunRecord` is a shared `TypedDict` specifying the JSON shape. It is **not a runtime
validator, artifact writer, or completed experiment runner**. The fixtures provide
strict-JSON examples for valid, invalid, and failed outcomes. Issue #11 should use
this single schema, add collection/validation and export, and reference it from
`docs/run_records.md` rather than invent a competing record. Neither issue depends
on finished optimizers or metrics. Coordinate any incompatible schema change by
incrementing `schema_version` and updating fixtures and consumers together.

| Required key | Content |
|---|---|
| `schema_version`, `kind`, `run_id` | Version `1`; `fixture` or `experiment`; unique ID for an actual run. Fixture IDs are deterministic examples. |
| `code` | Development Git commit and dirty state; if unavailable, null fields plus a provenance-error explanation. |
| `dataset`, `sample_ids` | Dataset/source identity and checksum where applicable; exact selected IDs in execution order. Record split/selection and reference-label provenance. |
| `configuration` | Representation/fit records and feature order, graph settings or exact fixture weights, objective/sign/penalties, solver/decoding, optimizer/hyperparameters/gradient route, budgets, backend, compilation, measurement grouping, and noise/mitigation settings when applicable. Use null for components a method does not use, such as graph/QAOA settings for direct K-means. |
| `seeds`, `versions` | Purpose-specific seeds and software/backend versions. Null means unused or unavailable, with an explanation where relevant. |
| `outputs` | Optimizer result and solver result, including parameters, predictions, costs, and termination reasons; null component outputs for unused stages or stages that failed before returning. |
| `validity` | Task-valid flag or null if unchecked, with a reason; separate metric eligibility stays with each metric. |
| `resources` | Training, final-evaluation, diagnostic, and total usage; retain consumed work after failures. Components sum to totals without double-counting nested optimizer counters. |
| `timing` | Named boundary, end-to-end seconds, stage/component seconds, and separately timed metrics/diagnostics; partial timing for failures. |
| `metrics` | Per-metric value or null plus reason, including not-computed and undefined cases. No placeholder numeric quality scores. |
| `status`, `failure_reason` | `completed` or `failed`; an invalid partition may be a completed execution with `validity.valid=False`. Record failure details instead of omitting its row. |
| `reuse` | Reused flag, source run ID, and cache key or null. Initial fixture/fresh runs use `False`, `None`, `None`. |

`preprocessing_to_partition_v1` starts at preprocessing an already selected feature
table and ends at a decoded partition or recorded failure. It includes required
graph construction, compilation, fitting/optimization, final sampling, and decoding;
it excludes download/loading, metrics, plots, and separate fixed-parameter noise/ZNE
diagnostics. Disclose shared-setup reuse and include its cost once in each method's
total where required. Keep optimizer-only time separately. Never claim zero elapsed
time for an unmeasured fixture: its timing fields are null.

Fresh execution is sufficient initially; advanced caching is deferred. If #11 later
reuses completed runs, the key must include data/checksum and ordered IDs, all
representation/fit/graph/objective/solver/optimizer/budget/seed inputs, backend and
versions, compilation, shots/grouping, noise/mitigation settings, and code identity.
A commit plus `dirty=True` is insufficient to identify changed code: include its
content identity or disable reuse. Label reuse and preserve the original run ID.

## Deterministic examples and checks

Open [04_pipeline_interfaces.ipynb](../notebooks/04_pipeline_interfaces.ipynb) to
inspect each handoff and the valid, invalid, and failed outcomes interactively.

From an environment with this package installed, the following is notebook-callable
and requires no data download or quantum package:

```python
import json
from quantum_clustering.fixtures import run_record_fixture

records = [run_record_fixture(outcome) for outcome in ("valid", "invalid", "failed")]
print(json.dumps(records, indent=2, allow_nan=False))
```

The fixture has four invented two-feature points, a hand-written similarity graph,
a classical squared-parameter objective, a one-evaluation optimizer stand-in that
does no search, and predetermined partition outputs. Its objective is unrelated
to the candidate clustering cost; its labels are not solver achievements. Null Git
metadata, versions, timings, and metrics are explicit fixture-only placeholders.
The optimizer uses one classical objective evaluation and zero quantum resources.

Run the existing offline suite, including `tests/test_interfaces.py`, with:

```sh
python -m unittest discover -s tests -v
```

Checks cover data/scaler/PCA compatibility, independent arrays, ID/order mismatches,
graph conventions, sign conversion, parameter shapes, gradient/resource budgets,
failure accounting, label permutation, invalid partitions, and JSON round trips
that retain all outcomes. Final graph/objective/decoding choices and the affordable
experiment matrix still require component review before dependent integration.
