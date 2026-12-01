# Reproducible runs and saved artifacts

The [Issue #11 runner](https://github.com/Zorng/QCluster-Lab/issues/11) saves a v1
`RunRecord` for each attempt. [K-Means](kmeans_baseline.md),
[spectral clustering](spectral_baseline.md), and [QAOA](qaoa_circuit.md#run-records)
use the same runner. The [WDBC comparison](end_to_end_comparison.md) shows how it
records all three methods on matched subsets. See the
[pipeline interfaces](pipeline_interfaces.md#run-record-handoff) for how components
pass results and resource usage to the runner.

## Run the demonstration

Open [14_experiment_runner.ipynb](../notebooks/14_experiment_runner.ipynb) using the
project Python environment and run its cells in order. It explains each step and
creates a fresh demonstration folder under ignored `results/runner_demo/`. The
fixture's assignments are predetermined. The runner measures its timings and
collects provenance when the notebook runs.

Install notebook and plotting tools if needed. From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
```

The same functions are callable from any Python script or later application:

```python
from pathlib import Path
from quantum_clustering.experiments import load_configuration, run_fixture_experiment

root = Path.cwd()  # QCluster-Lab
config = load_configuration(root / "configs/fixture_experiment.json")
record = run_fixture_experiment(config, project_root=root)
print(record["run_id"], record["status"], record["validity"])
print(record["outputs"]["artifacts"]["directory"])
```

The configuration declares the fixture representation, graph, objective, initial
parameters, optimizer, solver outcome, budget, execution mode, and unused seeds.
The fixture wrapper rejects unsupported algorithm/noise settings rather than
recording them as if they were executed. Change `solver.outcome` to `invalid` or
`failed` to exercise those scenarios. The demo uses synthetic data and runs
without a dataset download or a quantum device.

## Files for each attempt

The runner generates a UUID-based run ID by default. Each attempt gets its own
directory, which contains:

```text
results/<run-id>/
    input_features.csv
    record.csv
    summary.csv
    record.json
```

- `input_features.csv`: the selected input IDs, ordered columns, and values before
  the pipeline callback. It is a snapshot even if a component mutates its own copy.
- `record.json`: the authoritative, typed v1 record. It is written last, after the
  other exports; its presence is the completion marker for the export operation.
- `record.csv`: the complete record in one row. Nested dictionaries and lists are
  JSON text inside CSV cells. JSON remains authoritative for types and nulls.
- `summary.csv`: a readable row with status, validity/reason, times, costs, counters,
  and metric values/reasons. Null CSV values are empty cells, not zero measurements.

Directories are created exclusively. Existing IDs/files are never overwritten or
silently reused. Export/I/O failures raise to the caller; a partially written
directory without `record.json` is incomplete and is not a reusable result.
Input/configuration mistakes are rejected before execution. Ordinary exceptions
inside a started pipeline become failed records with partial outputs and timing.
Process termination or a notebook kernel being killed cannot guarantee a saved record.

## What the v1 record contains

The required top-level keys are defined once in `interfaces.RunRecord`.
`validate_run_record` adds strict-JSON and cross-field checks before save/load/export.

| Field | Collected content |
|---|---|
| `schema_version`, `kind`, `run_id` | Version 1; fixture/experiment distinction; unique attempt identity. |
| `code` | Development Git commit, tracked/untracked dirty state, and SHA-256 of Git-listed tracked/untracked files. Ignored data/results/environments are excluded. Unavailable Git information is null with a provenance error. The content digest identifies a working tree; it does not archive its code. |
| `dataset`, `sample_ids` | Supplied dataset/source identity and source-file checksum when applicable; exact selected IDs, ordered feature names/shape, and a computed selected-input checksum. |
| `configuration`, `seeds` | JSON snapshot of the requested settings and purpose-specific seeds. Component adapters must actually consume the settings they declare. |
| `versions` | Python, NumPy, and package versions, including scikit-learn, SciPy, and PennyLane. Missing packages have a null version. |
| `outputs` | Returned optimizer/solver data; reported representations and graph weights; errors and rejected misaligned solver output; artifact paths. When supplied, scoring features and aligned reference labels are retained separately for metric reproduction. |
| `validity` | Task-valid flag/reason, or null if validation was never reached. Metric availability is recorded separately. |
| `resources` | Training, final-evaluation, diagnostic, and total counters; explanations for unreported usage. |
| `timing` | UTC start/end, measured pipeline duration, declared shared setup, timing-boundary name, component durations, and separate metric time. |
| `metrics` | Results from configured metric callbacks, including Silhouette and ARI for the evaluated runner. Unavailable scores are null with a reason, such as `not_configured` when no callbacks are supplied. |
| `status`, `failure_reason` | Completion or failure and an explanation. Completed-but-invalid is retained as a distinct outcome. |
| `reuse` | Always `reused=False`, with null source run ID and cache key in this version. |

`feature_identity` hashes ordered IDs, ordered names, shape, and the selected values
as contiguous little-endian float64 bytes. Changing order, features, or values
changes that identity. This is distinct from the supplied original source-file
checksum. Synthetic fixtures have a named source and no original file checksum.

## Passing component outputs to the runner

`run_experiment(pipeline, features, *, dataset, configuration, ...)` is the reusable
entry point. The callback receives only `FeatureData` and a `RunTracker`; evaluation
features/diagnoses are separate arguments and are never passed to the pipeline.
Bind actual component settings through the callback/factory. For example:

```python
def pipeline(features, tracker):
    with tracker.stage("preprocessing"):
        representation = fitted_scaler.transform(features)
        tracker.record_representation(representation, fit=fitted_scaler.to_dict())
    with tracker.stage("graph"):
        graph = graph_builder(representation)
        tracker.record_graph(graph)
    with tracker.stage("solver"):
        result = solver(graph)
    return result
```

This is an integration pattern, not a ready-to-run graph solver: `fitted_scaler`,
`graph_builder`, and `solver` must be provided by their components. Feature-based
baselines can skip the graph. The runner checks the final IDs/order and requested
cluster count. The fixture wrapper demonstrates the full callback without needing
those algorithms. The main callback includes fitting/optimization, final sampling,
and decoding as appropriate; loaders/subset selection happen before it.

Use `tracker.stage(name, phase="training" or "final")` for nonoverlapping component
timers. Nested timers are rejected to avoid summing overlapping durations. Repeated
uses of the same name accumulate. Exceptions retain elapsed time for their stage.

`tracker.record_optimizer(result)` stores a returned `OptimizerResult` and adds its
complete resource totals to training. It retains separate optimizer attempts and
rejects recording the same object twice. Report each restart once. Do not also add
its internal objective/gradient increments through `record_usage`, which would
double-count them. `record_usage(phase, usage)` is for additional nonoverlapping
work or adapters without an optimizer result. Explicit zero means measured/known
zero usage; unreported training/final phases remain null with an explanation, and
totals involving unknown stages remain null.

Adapters with partially exposed counters can use
`record_partial_usage(phase, counters, reason=...)`, supplying all four counter
keys and an explanation for any null value. For direct K-Means, internal SSE
evaluation counts are unavailable, while shots, circuits, and gradients are
known zero. Unknown counters remain unknown when additional usage is added.
The K-Means adapter and its recorded fits are described in
[kmeans_baseline.md](kmeans_baseline.md).

Every Adam derivative setting, SPSA perturbation, calibration, monitoring call,
and restart belongs to the adapter's usage totals. A Python call is not a quantum
execution. The adapter must preflight the remaining budget before a complete
gradient or perturbation unit. The tracker additionally detects reported training
overruns, preserves the consumed work, and fails the run; it cannot undo a device
request or infer hidden counters. An `ObjectiveFailure` carries a failed request's
resource delta; let the runner charge that delta once to the failing stage's phase.

This initial runner does not execute separate fixed-parameter noise/ZNE diagnostics:
their resource count is genuinely zero and their duration is null. Keep them out
of the main callback. A later diagnostic hook can extend the same staged record.

## Timing and metrics

The named boundary is `preprocessing_to_partition_v1`: begin processing an already
selected feature table, then finish with a decoded partition or recorded failure.
It includes the callback's necessary preprocessing, graph construction, compilation,
optimization/fitting, final sampling, decoding, and local tracking overhead.
Provenance collection, input snapshotting, metrics, artifact exports, tables, and
plots are outside this timer. Fixture times measure handshake overhead only.

If setup was performed once and reused, supply its measured
`shared_setup_seconds`. End-to-end time is the measured callback duration plus that
declared cost once per method; both quantities remain separately visible. Do not
add setup again if it already ran inside the callback's timer.

Metric implementations are optional callbacks. Issue #22 provides primary
Silhouette/ARI adapters in [clustering_evaluation.md](clustering_evaluation.md).
Supply `metrics={name: callback}`, shared scaled original `evaluation_features`,
and separate `evaluation_labels` when needed. A callback receives the checked
scoring representation, the valid solver result, and ID-aligned labels or `None`.
It must calculate only the requested evaluation score and must not tune the solver.
Scoring coordinates and references are independently checked and aligned by ID.
External `ari` does not require geometry; a reference error does not block internal
metrics. `evaluation_metadata` describes a supplied scoring space; the recommended
`run_evaluated_experiment` wrapper records its prepared shared space automatically.

Invalid/failed partitions skip callbacks. `MetricUnavailable(reason)` describes an
expected limitation, such as a valid two-observation partition lacking a defined
Silhouette. Other callback errors and nonfinite/nonnumeric scores also become null
values with explanations. They do not erase the completed clustering attempt.
Metric time includes scoring-data checks/alignment and remains separate from the
pipeline timer. With no callbacks supplied, Silhouette and ARI remain unconfigured.
Partition diagnostics are saved separately from solver-contract validity, and the
summary CSV includes quality validity, actual observed sizes, and metric time.

## Tables, plots, and fresh execution

`summary_rows(records)` returns ordinary dictionaries, one per attempt. The notebook
can display them as a pandas table, with a plain-Python fallback. `export_summary_csv`
and `export_records_csv` write all supplied records, including failures.

`plot_run_summary(records, path)` uses the optional Matplotlib notebook dependency.
It shows outcome counts and per-run recorded time; all rows remain present and null
times are labeled `not measured`. It does not invent clustering-quality scores or
claim that fixture runtimes predict quantum performance. Plot files are generated
artifacts under `results/`, with source run IDs in the accompanying JSON/CSV records.

Caching is disabled. Every call executes afresh and gets a new ID unless one is
explicitly supplied; an existing ID raises before pipeline execution. Loading a
record for inspection is not computational reuse. If reuse is introduced later,
keys must cover code/content identity, data/checksums and ordered IDs, all fitting,
graph, objective, solver/optimizer, seed, budget, backend/version, compilation,
shots/grouping, and noise/mitigation inputs, with explicit reuse labeling. The
current validator rejects records claiming reuse. Advanced caching and web execution
remain deferred.
