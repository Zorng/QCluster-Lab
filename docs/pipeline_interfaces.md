# Shared pipeline interfaces and fixtures

The shared v1 interfaces from [Issue #10](https://github.com/Zorng/QCluster-Lab/issues/10)
define what preprocessing, graph builders, optimizers, solvers, and the experiment
runner pass to one another. They reuse the data, scaling, and classical PCA interfaces
from issues #1–#3. Each experiment supplies its own settings and budgets.

The contracts are in `src/quantum_clustering/interfaces.py`. The synthetic examples
in `src/quantum_clustering/fixtures.py` demonstrate the handoffs using predetermined data.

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

## Run-record handoff

The [Issue #11 runner](https://github.com/Zorng/QCluster-Lab/issues/11) passes the
selected `FeatureData` and a `RunTracker` to each pipeline. Components use the
tracker to report their outputs and resource usage, then the pipeline returns a
`SolverResult`. Evaluation features and reference labels go to the runner
separately. The runner combines these inputs and outputs in a v1 `RunRecord`.

`interfaces.RunRecord` defines the shared type. The runner validates and saves
records using the [schema, timing rules, and export formats](run_records.md).
Coordinate incompatible changes by incrementing `schema_version` and updating
fixtures and consumers together.

## Deterministic examples and checks

Open [10_pipeline_interfaces.ipynb](../notebooks/10_pipeline_interfaces.ipynb) to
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
that retain all outcomes.
