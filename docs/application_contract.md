# Application screens and frontend/backend contract (proposal)

This is the design for [Issue #24](https://github.com/Zorng/QCluster-Lab/issues/24). It
proposes the screens of the React experiment interface, the HTTP API between that
interface and a FastAPI backend, and where the boundary between them sits.

**Status: agreed by the #24 owner on 2026-12-02; the open decisions below are still open.**
The fixture-mode interface in `app/frontend/` (#25) implements these shapes against saved
records. The FastAPI backend in `app/backend/` (#39) implements them live, and the interface's
live mode (#26, `npm run dev:live`) calls it through `src/api/httpClient.ts`. Fixture and live
responses are built with the same `app/backend/qcluster_api/contract.py`.

The contract reuses what the pipeline already produces:

- inputs and handoffs from [pipeline_interfaces.md](pipeline_interfaces.md) (#10);
- the v1 run record and its exports from [run_records.md](run_records.md) (#11);
- metric values and reasons from [clustering_evaluation.md](clustering_evaluation.md) (#22);
- method settings from `configs/` and the method docs.

It does **not** define a second result format. A completed run is returned as the
existing v1 `RunRecord`, unchanged, plus a small API envelope (status and download links).

## Principles

| Rule | Consequence for the UI and API |
|---|---|
| **Labels never enter an algorithm.** Diagnoses (`B`/`M`) are reference data for evaluation only. | The diagnosis column is never offered as a feature, a projection axis or a selection criterion. It appears only as a reference in results (ARI, an optional reference overlay). The API rejects any request that names it as a feature. |
| **Unavailable is not zero.** | Every metric is `{value, reason}`. `value: null` is shown with its reason ("not configured", "undefined for one group"). `0.0` is shown as a real score. |
| **Supported, planned and unavailable are visibly different.** | `GET /capabilities` lists each option with a status. Planned options are shown disabled with a reason, never hidden behind a working-looking control. |
| **Projections are not clustering representations.** | A 2-D picture of the samples is a display projection, labelled as such. The representation the algorithm used (scaled features, PCA scores or a graph) is reported separately from it. |
| **Simulation is labelled as simulation.** | Every quantum result states the device (an ideal PennyLane simulator today) and shows `hardware: false`. Resource counts (circuits, shots) are simulator counts. |
| **One attempt, one record.** | Each method run is its own run record with its own `run_id`, including invalid and failed attempts. A comparison groups several run IDs; it never merges or averages them. |
| **Algorithms stay in the Python package.** | The backend calls existing functions (`run_kmeans_experiment`, `run_spectral_experiment`, …). The frontend never computes clusters, metrics or projections. |

## Workflow

```text
Dataset ─▶ Features & preprocessing ─▶ Experiment ─▶ Run status ─▶ Results ─▶ Export
 (validate)     (choose, scale, PCA)     (preset /       (queued /      (per run,
                                          advanced)       running /      compare)
                                                          failed)
```

Defaults come first: the prepared WDBC dataset, all 30 features, z-score scaling, a
preset experiment. Every default can be opened under **Advanced** and changed.

## Capabilities today

What a backend could run now with existing functions, and what must be shown as
unavailable. `GET /capabilities` returns this table as data (example below).

| Area | Option | Status | Source / reason |
|---|---|---|---|
| Dataset | Prepared WDBC file (569 rows, 30 features, checksum-verified) | supported | `load_wdbc` (#1) |
| Dataset | Upload your own CSV | **planned** | No general CSV loader exists; `load_wdbc` reads only the WDBC format |
| Dataset | Missing values | **rejected** | Current policy: the loader and scaler reject missing or nonnumeric values; there is no imputation |
| Subset | Seeded random subset of *n* rows, label-free | supported | `select_subset(features, n, seed)` |
| Features | Choose any of the 30 numeric features | supported | `select_features` keeps columns in dataset order. Diagnosis remains separate. |
| Preprocessing | `zscore` or `range` scaling | supported | `fit_scaler` (#2) |
| Preprocessing | Classical PCA, *k* components | supported | `fit_pca` (#3) |
| Preprocessing | Quantum-assisted (measured) and paired PCA | supported | Both the historical full-feature preset and the live selected-feature preset fit on all WDBC rows with z-score scaling and a server-defined budget. |
| Method | Direct K-Means | supported | `run_kmeans_experiment` (#21) |
| Method | Spectral clustering on a similarity graph | supported | `run_spectral_experiment` (#13, #14) |
| Method | QAOA on the graph objective (ideal simulation) | supported | `run_qaoa_experiment` (#16, #37); at most 20 samples |
| Graph | Full RBF, k-NN union, k-NN mutual; σ fixed or median | supported | `GraphConfig` (#13) |
| Metrics | Silhouette (shared scaled original space), ARI | supported | #22 |
| Metrics | Davies–Bouldin, resampling stability | **planned** | Deferred in #22 |
| Execution | Ideal simulation | supported | PennyLane `default.qubit` |
| Execution | Gate noise (independent Pauli depolarization after each executed gate; synthetic rates 0.002 / 0.01) | supported, frozen angles only, ≤ 8 samples | `QAOANoise(gate=…)` (#49), `default.mixed` density matrix |
| Execution | Readout noise (assignment errors from the IBM `ibm_boston` calibration screenshot, one row per wire) | supported, frozen or optimized angles (applies during training too, #55), ≤ 8 samples | `QAOANoise(readout=…)` (#49) |
| Execution | Zero-noise extrapolation | supported as a diagnostic | A completed eligible QAOA run can be used with [`POST /api/v1/diagnostics/zne`](#frozen-parameter-zne-diagnostics-83). Notebook 21's historical results are available separately under Saved studies. |
| Execution | Hardware | **planned** | Not implemented |
| Mode | Classification | **later, separate mode** | Out of scope for this interface |
| Export | `record.json`, `record.csv`, `summary.csv`, `input_features.csv` | supported | #11 runner |

### Limits the UI must enforce (and the API must re-check)

| Limit | Value | Why |
|---|---|---|
| QAOA subset size | 2 ≤ *n* ≤ 20 | One qubit per sample; statevector memory is 2ⁿ (`EXACT_MAX_VERTICES`). A lower default (for example 12) is an open decision |
| Noise subset size | 2 ≤ *n* ≤ 8 | Gate noise simulates a density matrix (`MAX_GATE_NOISE_QUBITS`); the readout calibration has 8 rows |
| Noise angles | gate noise: frozen (`parameters`), no optimizer; readout noise: frozen or optimized | `run_qaoa_experiment` rejects optimization under gate noise; readout noise is applied during training since #55 |
| QAOA depth *p* | ≥ 1 | Two-qubit gates grow as *p*·*n*(*n*−1)/2 |
| QAOA shots | final ≥ 1; training ≥ 0 (0 = exact expectation) | `QAOAConfig` |
| Spectral / graph subset | 2 ≤ *n* ≤ 569; k-NN needs neighbours < *n* | Dense *n*×*n* matrices; fine at WDBC size |
| K-Means subset | 2 ≤ *n* ≤ 569 | Needs at least *k* distinct rows |
| PCA components | 1 ≤ *k* ≤ min(*n* − 1, features, rank) | `fit_pca` |
| Measured and paired PCA | Historical preset uses 30 features and *k* = 2 or 4. The selected-feature preset requires two effective features and *k* below the effective feature count, up to 4. | [Selected-feature PCA](#selected-feature-pca) |
| Clusters | *k* = 2 | Current solver contract for all methods |

When a value is outside a limit, the UI disables **Run** and says which limit and why,
before any request is sent.

## Screens

Sketches are low-fidelity: they fix content and states, not styling.

### 1. Dataset

```text
┌ QCluster Lab ─────────────────────────────────────────── [Simulation only] ┐
│ ① Dataset   ② Features   ③ Experiment   ④ Runs                              │
├─────────────────────────────────────────────────────────────────────────────┤
│ Choose data                                                                  │
│  (•) Prepared: WDBC breast cancer (UCI, CC BY 4.0)                           │
│  ( ) Upload CSV                              [disabled] Planned: no general  │
│                                                          CSV loader yet      │
│ Validation                                          ✓ passed                 │
│  Rows 569 · numeric features 30 · unique IDs 569 · missing values 0          │
│  Checksum d606af41…  ✓ matches data/README.md                               │
│  Reference column "diagnosis" (B 357 / M 212): evaluation only, never a      │
│  feature                                                                     │
│                                                          [ Continue → ]      │
└─────────────────────────────────────────────────────────────────────────────┘
```

States: **loading** (spinner, "Validating…"); **failed** (list each problem with its
row/column, for example "row 17: missing value in texture_mean; missing values are
rejected, no imputation"; Continue disabled); **file absent on server** ("Prepared
dataset not found on the server. Download it as described in data/README.md").

### 2. Features and preprocessing

```text
│ Features (30 of 30 selected)                    [Select all] [Clear]        │
│  Mean   ☑ radius ☑ texture ☑ perimeter … ☑ fractal_dimension               │
│  SE     ☑ radius …                                                           │
│  Worst  ☑ radius …                                                           │
│  (diagnosis is not listed: it is reference data)                             │
│ Scaling    (•) z-score   ( ) range                                           │
│ Reduction  ( ) none  (•) classical PCA, components [2]                       │
│            ( ) quantum PCA                     [disabled] Demonstration only:│
│                                                exactly 2 features, k = 1;    │
│                                                see the PCA comparison view   │
│ ▸ Advanced: scaler fit population (full dataset ▾)                           │
```

Validation: at least one feature; PCA *k* within limits ("k must be ≤ 7 for 8
samples"); scaling that drops constant columns is reported, not hidden.

### 3. Experiment

```text
│ Preset                                                                       │
│  [■ Classical baselines]  K-Means + spectral · 40 samples · seed 42          │
│  [□ Small QAOA]           QAOA p = 1 + K-Means + spectral · 12 samples       │
│ Subset   size [40]  seed [42]        (label-free random rows)                │
│ Methods  ☑ K-Means   ☑ Spectral   ☑ QAOA                                     │
│ Evaluation ☑ Silhouette ☑ ARI (uses diagnoses after clustering only)        │
│ ▸ Advanced                                                                   │
│    Graph: kind [k-NN RBF ▾] σ [median ▾] neighbours [10] symmetrize [union]  │
│    K-Means: init k-means++ · n_init 10 · seed 42 · max_iter 300              │
│    QAOA: p [1] λ [1.0] training shots [0] final shots [1024]                 │
│          optimizer [COBYLA ▾] budget [80 evaluations] start [0.2, 0.2]       │
│ ⚠ QAOA needs ≤ 20 samples (one qubit per sample). Current: 40. Reduce the    │
│   subset or untick QAOA to run.                                              │
│                                    [ Run 3 experiments ] (disabled: limit)   │
```

The button states how many runs (one per method) a submission creates. It is disabled
while a submission is in flight, so a double click cannot submit twice.

### 4. Run status

```text
│ Comparison cmp-7f3a…  submitted 14:02                                        │
│  K-Means   run-28e4…  ● completed   0.13 s                [View]             │
│  Spectral  run-91bc…  ◌ running     stage: graph           [—]               │
│  QAOA      —          not requested                                          │
```

States: **queued**, **running** (with the current stage when the backend knows it),
**completed**, **completed but invalid** (amber, with the validity reason, for
example `only_one_nonempty_group`), **failed** (red, with `failure_reason`; partial
timing and resources still viewable), **lost** (the backend restarted and no record
was saved; see open decision 4). Polling stops when every run is finished or the user
leaves the screen.

### 5. Results

```text
│ run-28e4…  K-Means · experiment · completed · valid       [Simulation: n/a]  │
│ Clusters      0: 6 samples   1: 2 samples   (singletons 0)                    │
│ Metrics       Silhouette 0.409   ARI 1.000                                   │
│               DBI: unavailable (planned)                                     │
│ Cost          K-Means SSE 57.77 (not comparable with other methods' costs)   │
│ Resources     circuits 0 · shots 0 · objective evaluations: unknown (library │
│               does not expose them)                                          │
│ Time          0.13 s pipeline · 0.004 s metrics · boundary preprocessing→    │
│               partition                                                      │
│ Projection    [scatter]  Display projection: PCA-2 of the scaled evaluation  │
│               space. Not the clustering representation.                      │
│               ☐ overlay reference diagnoses (evaluation only)                │
│ Provenance    commit 901feeb · clean · dataset checksum ✓ · seeds …          │
│ ▸ Configuration snapshot (JSON)                                              │
│ Export  [record.json] [record.csv] [summary.csv] [input_features.csv]        │
```

A comparison view lists several runs side by side, one column per run, using the same
rows. It never averages runs or adds a combined score. Costs from different methods
are shown in separate rows with a "not comparable" note.

**QAOA runs** add, from `outputs.qaoa`: the selected assignment's cost, the sampled
mean cost (an estimate of the expectation, not the answer's cost), the most frequent
string for contrast, valid shots out of total shots, the answer-selection policy name,
qubits and two-qubit gates per layer, and training versus final-sampling circuits and
shots. A completed run with no two-group sample is shown as invalid with reason
`no_two_group_assignment_sampled`; a failed optimizer shows `optimizer_failed: …`.

**The circuit** of a QAOA run is drawn by the client from the record itself, so the record must
keep `outputs.graph.weights`, `configuration.qaoa.penalty`, `outputs.qaoa.circuit.p` and the angles
(`configuration.parameters.fixed`, or `outputs.qaoa.parameters` for optimized runs). No extra
endpoint is needed. Display settings and run defaults are client-only and never sent.

**Noisy runs** also show `configuration.execution.noise` (the gate rates and placement, and the
per-wire readout probabilities with their source), the simulator (`default.mixed` for gate
noise), the frozen angles and their source run, and
`outputs.qaoa.exact_probability_expectation` labelled as the expectation **under the configured
noise**. A noise comparison shows each condition's shift from the ideal run at the same angles,
next to the selected assignment's cost, which may not change.

**Empty states:** no runs yet ("Run an experiment to see results"); a metric that is
not configured; an invalid partition (metrics hidden, reason shown); a failed run
(failure reason, partial timing and resources, no cluster sizes).

## API

Base path `/api/v1`, JSON over HTTP. Field names follow the Python records
(snake_case). Times are ISO 8601 UTC. IDs are opaque strings.

| Method and path | Purpose |
|---|---|
| `GET /capabilities` | Supported, planned and unavailable options, with limits and reasons |
| `POST /datasets/validate` | Validate a prepared dataset (or, later, an uploaded CSV) and return its schema |
| `POST /runs` | Submit one comparison: one run per selected method |
| `GET /comparisons/{comparison_id}` | Status of every run in a submission |
| `GET /runs/{run_id}/status` | Lightweight status for polling |
| `GET /runs/{run_id}` | The v1 run record in an envelope with download links |
| `GET /datasets` | `{"datasets": [{dataset_id, name, license, n_rows}]}` (`n_rows` null when the file is absent or invalid) |
| `GET /runs` | Summary rows of saved runs (`summary_rows`), newest first |
| `GET /runs/{run_id}/exports/{file}` | Download `record.json`, `record.csv`, `summary.csv` or `input_features.csv` |

### Quantum-assisted PCA runs (#71)

A request selects the bounded preset in `preprocessing`; everything else in the request is as before:

```json
"preprocessing": {"scaling": "zscore", "pca_components": 2, "pca_method": "quantum",
                  "quantum_pca": {"preset": "wdbc_full_feature_v1", "seed": 7}}
```

| Rule | Value | Otherwise |
|---|---|---|
| Dataset, features | `wdbc`, all 30 features in source order (`features` omitted or complete) | `422 invalid_field` |
| Scaling | `zscore`, fitted on all 569 rows | `422 invalid_field` |
| Retained dimension | `pca_components` ∈ {2, 4} | `422 limit_exceeded` |
| Measurement budget | fixed by the server (`configs/full_feature_pca.json`: 12 phase bits, 1,048,576 discovery shots, 8,192 shots × 243 tomography settings); not client-settable | unknown fields `422` |
| `quantum_pca.seed` | integer 0 … 2³²−1 (the measurement seed) | `422 invalid_field` |
| Clustered subset | `subset.n_samples` / `seed` as for any run, with each method's own limits (QAOA ≤ 20, noise ≤ 8) | as today |

The **fitting population** (all 569 rows, every feature) and the **clustered samples** (the
label-free subset) are different and both recorded. One measured fit is made **per submission**
and reused by its runs after checking the scaled input matches; it is saved as a fit record
(`<results dir>/fits/<representation_id>.json`) that carries its full cost: discovery and tomography
shots including rejected ones, settings, and fit time. Each run record names it in
`configuration.representation.input_metadata` (`pca_source_id`, `fit_population`, `feature_order`,
`fit_input_sha256`, `quantum_pca_seed`, `fit_cost_accounted_in`) and is charged nothing for PCA.

Job stages: `representation_fit` (scaling and measured PCA, first run of the submission only),
`subset`, `evaluation_space`, then the method. If reconstruction fails (for example unresolved phase
peaks), every run of the submission ends `failed` with `error` naming the reason and the failed
fit record is kept; there is **no classical fallback**. A completed run's envelope adds
`representation_fit` (the fit's ID, status, dimension, seed, fitting population, feature order,
measurement resources and timing) and a `representation_fit.json` link.

Status values: `supported` (the API runs it), `study_only` (implemented as a notebook study whose
saved results are readable, never run by the API), `saved_results` (a study kind under
`area: "study"`), `planned`, `rejected`. A `POST /api/v1/runs` method entry with
`mitigation: "zne"` is refused with `501 capability_study_only` before any data is read.
Use the separate diagnostic endpoint for live ZNE.

### Selected-feature PCA

Live clients can discover the `preprocessing/quantum_pca_selected` capability. Send the preset
`wdbc_selected_features_v1` and the usual top-level `features` list. This fragment shows a paired
comparison of one retained component from two named inputs.

```json
{
  "features": ["mean_radius", "mean_texture"],
  "preprocessing": {
    "scaling": "zscore",
    "pca_components": 1,
    "pca_method": "compare",
    "quantum_pca": {"preset": "wdbc_selected_features_v1", "seed": 7}
  }
}
```

Use `pca_method: "quantum"` for the measured fit alone. Each fit uses all WDBC rows and the named
columns in dataset order. At least two selected features must remain after dropping constant
columns. The retained dimension must be smaller than both that count and the fitting row count,
with a maximum of four. The phase and per-setting shot budgets come from the historical server
configuration. The tomography setting count comes from the effective feature-register size.
The fit export records the selected and effective features, the register sizes, and measurement work.

For these requests, Silhouette uses all 30 original features, z-scored on the full WDBC dataset.
Paired runs with median bandwidth use that same scaled space to choose one bandwidth. Each branch
builds its graph from its own reduced coordinates. ARI uses diagnoses only for evaluation.
The run metadata records `evaluation_policy: "full_original_zscore"`. Ordinary classical PCA
continues to fit the selected columns on the clustered subset and uses the existing selected-feature
scoring space. The historical `wdbc_full_feature_v1` preset keeps its existing rules.

### Classical versus quantum-assisted PCA (#78)

`preprocessing.pca_method: "compare"` (with the same `quantum_pca: {preset, seed}` and the preset's
rules: WDBC, all 30 features, z-score, *k* = 2 or 4) runs a controlled comparison in one submission:

- **One population, two fits.** One z-score transform is fitted on all 569 unlabeled rows and 30
  features; classical PCA (covariance eigenvectors) and the measured subspace are both fitted on
  that same scaled input at the same *k*. Each fit is made once per submission, saved as
  `fits/<pca-id>.json` with its full cost, and reused by every run of its branch. The single-method
  paths keep their own populations: classical PCA alone still fits on the clustered subset, and
  quantum-assisted PCA alone on all rows.
- **Every method on both.** The server queues each method entry twice, classical branch first;
  `runs[].representation` / `GET /runs/{id}/status.representation` say which. Both branches use the
  same ordered sample IDs, seeds, solver budgets and **one** RBF bandwidth: the median pairwise
  distance of the subset in the shared z-scored original features (`bandwidth_policy:
  "shared_scaled_original_subset_median"`, recorded with `graph_sigma` in each run's
  `input_metadata`). At most 12 runs per submission (`422 limit_exceeded`, field `methods`).
- **No substitution.** A failed or unresolved measured fit fails that branch's runs with the reason;
  classical PCA never stands in for it, and the classical branch still completes.
- **`representation_comparison`** (on `GET /comparisons/{id}`, on every paired run envelope and at
  the top of the result bundle):

```json
{"available": true, "reason": null, "same_fit_input": true,
 "population": {"n_samples": 569, "n_features": 30, "scaling": "zscore", "labels_used": false},
 "agreement": {"components": 2, "subspace_agreement": 0.998, "principal_angles_radians": [0.01, 0.06],
               "projector_distance": 0.06},
 "branches": {"classical": {"…": "fit summary, with captured_variance and resources"},
              "quantum": {"…": "fit summary, with captured_variance and resources incl. rejected shots"}}}
```

`subspace_agreement` is the mean squared cosine of the principal angles (‖V_cᵀV_q‖²_F / *k*: 1 for the
same subspace, 0 for orthogonal ones). Like the projector distance it depends only on the two spans,
so flipping, reordering or rotating axes leaves it unchanged; measured axes are never compared one by
one as if they were ordered components. `captured_variance` is the share of the scaled population's
total variance inside each subspace. When a fit is missing or failed, `available` is `false`,
`agreement` is `null` and `reason` says why. The browser shows these values; it computes none of them.

### Frozen-parameter ZNE diagnostics (#83)

The diagnostic estimates expected cost at the frozen angles of one completed QAOA run. It leaves the
source partition, Silhouette, and ARI unchanged. The `execution/zne` capability is `supported` and
reports `n_samples: {min: 2, max: 8}`, at most 600 gates at scale 5, and 1–30 repeats with a default
of 30. The server uses scales 1, 3, and 5 and a matched budget of 3,072 shots per estimate per repeat.
It applies synthetic gate depolarization with readout noise disabled. [ZNE study configuration](../configs/zne_experiments.json)

Send **`POST /api/v1/diagnostics/zne`** with an `Idempotency-Key` header and the ID of a completed QAOA run. The optional `repeats` field defaults to 30.

```json
{"source_run_id": "run-0123456789abcdef0123456789abcdef", "repeats": 30}
```

- **Source.** The server's own saved record, or, when the server no longer holds it (`410
  source_removed`, `404 run_not_found`), the browser's saved bundle (#76): the exact text and its
  SHA-256, checked, parsed, and required to contain that run's record made on a dataset with the
  server's checksum. Send it as the optional `source_bundle` object with `text` and `sha256` fields.
  The API accepts the bundle content directly and records its origin as `server_record` or
  `browser_bundle` in `parameter_source.kind`. For a browser bundle it also records the digest.
- **Checked before scheduling** (`422` with a specific `code`): a valid v1 run record
  (`source_record_invalid`), a QAOA run (`source_not_qaoa`) that completed (`source_not_completed`),
  depth and penalty (`source_incomplete`), objective constants identical to this code's
  (`objective_mismatch`), `2p` finite final angles (`frozen_angles_missing`), the saved graph on the
  run's own sample IDs (`graph_identity_mismatch`, `graph_invalid`), at most 8 qubits
  (`too_many_qubits`) and at most 600 gates at scale 5 (`too_many_gates`). Nothing is refitted,
  re-optimized or substituted; there is no ideal or classical fallback.
- **Answer `202`:** `{comparison_id, diagnostic_id: "zne-…", source_run_id, runs: [{method:
  "zne_diagnostic", run_id: "zne-…", state}], job_token}`. The diagnostic is one queued job of its
  own submission, so status, bundle, receipt and retention work as for runs.
- **Stages:** `reconstruction` → `simulation` (exact ideal reference and gate-noise scales 1, 3, 5,
  then the repeats) → `record`. Terminal states `completed` / `failed` (with `error`).
- **`GET /api/v1/diagnostics/{diagnostic_id}`** returns the job status plus `source_run_id` and `record` (null until
  written); `410 results_removed` after cleanup.

**The record** (`<results dir>/<diagnostic_id>/diagnostic.json`, kind `qaoa_zne_diagnostic`, schema
1) keeps everything from `run_zne_diagnostic`: configuration (seeds, total shots, gate-noise model with
readout disabled, objective, depth, frozen angles, graph weights, scales, intercept weights
`13/12, 1/3, −5/12`), every circuit stage (gates, channels, attempts, executions, expectation),
every repeat (each scale's sample with its child seed and shots, **unclipped** extrapolation, and
`discarded` samples when a scale failed), and the summary (unmitigated vs ZNE: completed, paired,
shots, bias, variance, MAE, RMSE). Unmitigated and ZNE use **equal total shots per repeat**
(3,072 at scale 1 vs 1,024 at each of 1, 3, 5). `resources.diagnostic` counts simulator executions
separately from sampled shots; `circuit_execution_attempts` includes failed attempts. The exact ideal
expectation evaluates the estimates only; it never selects anything. Added by the API:
`diagnostic_id`, `source_run_id`, `comparison_id`, `feasibility`, `noise_model` and
`reconstruction_check`: for an ideal source, the rebuilt circuit's exact ideal cost must equal the
source record's within 1e-8, otherwise the diagnostic is `failed` with "reconstruction mismatch".

**In bundles,** a submission's diagnostics are listed under `diagnostics: [{diagnostic_id,
source_run_id, state, error, submitted_at, started_at, finished_at, record}]` (`runs` may then be
empty); `complete` covers both. Cleanup removes the diagnostic folder with its submission.

### `GET /capabilities` (excerpt)

```json
{
  "api_version": 1,
  "execution": {"mode": "simulation", "hardware": false, "device": "default.qubit"},
  "options": [
    {"area": "method", "id": "kmeans", "status": "supported"},
    {"area": "method", "id": "spectral", "status": "supported"},
    {"area": "method", "id": "qaoa", "status": "supported",
     "limits": {"n_samples": {"min": 2, "max": 20}, "p": {"min": 1},
                "final_shots": {"min": 1}, "optimization_shots": {"min": 0}},
     "optimizers": ["cobyla", "spsa", "adam"]},
    {"area": "preprocessing", "id": "quantum_pca", "status": "supported"},
    {"area": "preprocessing", "id": "quantum_pca_selected", "status": "supported"},
    {"area": "dataset", "id": "csv_upload", "status": "planned",
     "reason": "no general CSV loader"},
    {"area": "metric", "id": "davies_bouldin", "status": "planned"}
  ],
  "missing_data_policy": "reject",
  "n_clusters": [2]
}
```

### `POST /datasets/validate`

Request:

```json
{"dataset_id": "wdbc"}
```

Response `200`:

```json
{
  "dataset_id": "wdbc",
  "valid": true,
  "source": {"name": "UCI WDBC", "license": "CC BY 4.0",
             "sha256": "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a",
             "checksum_matches_documented": true},
  "n_rows": 569,
  "id_field": "first field: original sample ID, kept as a string",
  "features": [{"name": "mean_radius", "group": "mean"}, "… 30 in source order …"],
  "reference": {"name": "diagnosis", "role": "evaluation_only",
                "counts": {"B": 357, "M": 212}},
  "checks": {"unique_ids": true, "missing_values": 0, "nonfinite_values": 0,
             "duplicate_feature_rows": 0, "zero_variance_features": []},
  "problems": []
}
```

When validation fails, the response is still `200` with `"valid": false` and each
problem listed (`{"row": 17, "column": "texture_mean", "code": "missing_value",
"message": "…"}`). A malformed request is `422`.

### `POST /runs`

Header `Idempotency-Key: <uuid>` is required. Resending the same key returns the
original response instead of starting new runs.

```json
{
  "dataset_id": "wdbc",
  "subset": {"n_samples": 40, "seed": 42},
  "features": ["mean_radius", "mean_texture", "… or omit for all 30 …"],
  "preprocessing": {"scaling": "zscore", "pca_components": 2},
  "methods": [
    {"method": "kmeans", "config": {"n_init": 10, "random_state": 42}},
    {"method": "spectral",
     "graph": {"kind": "knn_rbf", "sigma": "median_pairwise_distance",
               "n_neighbors": 10, "symmetrization": "union"}}
  ],
  "evaluation": {"metrics": ["silhouette", "ari"], "space": "zscore_original_features"}
}
```

A QAOA method entry, accepted only when `subset.n_samples` ≤ 20. Its fields map to
`QAOAConfig`, `OptimizerConfig`, `OptimizationBudget` and `initial_parameters` of
`run_qaoa_experiment`. Send `"parameters": [γ₀, β₀, …]` instead of `optimizer`, `budget`
and `initial_parameters` to run fixed angles:

```json
{"method": "qaoa",
 "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"},
 "config": {"p": 1, "penalty": 1.0, "optimization_shots": 0, "final_shots": 1024, "seed": 1234},
 "optimizer": {"method": "cobyla", "seed": 42},
 "budget": {"max_objective_evaluations": 80, "max_shots": 0},
 "initial_parameters": [0.2, 0.2]}
```

**Noise conditions (#49).** A request may contain one QAOA entry per condition, all with the
same frozen angles and seed, so the conditions are paired. `noise` selects the server's declared
models (rates and calibration come from `configs/noise_experiments.json`, not from the client);
`null` is ideal. Noise needs at most 8 samples, and gate noise needs `parameters`; the API answers
`422 limit_exceeded` or `422 noise_requires_frozen_angles` otherwise. Since #55, a readout-only
entry may instead carry `optimizer`, `budget` and `initial_parameters` (readout noise then applies
during training too). The comparison displays an exact expected-cost shift only when it can match an
ideal reference's dataset, ordered samples, graph weights, objective, depth, frozen angles and
provenance, and final sampling settings. It uses `timing.end_to_end_seconds` for time to partition
in charts, tables, and run details. Measured PCA fit work remains separately reported.
`parameter_source_run_id` records which optimized run the angles came from:

```json
{"method": "qaoa", "graph": {"kind": "full_rbf", "sigma": "median_pairwise_distance"},
 "config": {"p": 1, "penalty": 1.0, "final_shots": 1024, "seed": 4901},
 "parameters": [0.31, 0.42], "parameter_source_run_id": "run-7ed78a24…",
 "noise": {"gate": true, "readout": false}}
```

Response `202`:

```json
{
  "comparison_id": "cmp-7f3a…",
  "runs": [
    {"method": "kmeans", "run_id": "run-28e47b2af8324291b324188319953bfd", "state": "queued"},
    {"method": "spectral", "run_id": "run-91bc…", "state": "queued"}
  ],
  "job_token": "5c1e…(64 hex)"
}
```

`job_token` (#77) is the credential for this submission's result bundle and receipt; the client keeps
it with its pending experiment (see *Result bundles, browser receipts and retention*).

Errors use one shape:

```json
{"error": {"code": "limit_exceeded",
           "message": "QAOA needs at most 20 samples (one qubit per sample)",
           "field": "subset.n_samples", "limit": 20, "value": 40}}
```

| Status | `code` examples |
|---|---|
| `422` | `invalid_field`, `limit_exceeded`, `reference_column_as_feature`, `unknown_feature`, `noise_requires_frozen_angles`, `idempotency_key_required`, `dataset_invalid` (the prepared file cannot be loaded) |
| `409` | `idempotency_conflict` (same key, different body) |
| `501` | `capability_planned` (for example a CSV upload or zero-noise extrapolation today) |
| `404` | `dataset_not_found`, `run_not_found`, `comparison_not_found`, `run_incomplete`, `export_not_found` |

Unknown fields are rejected (`422 invalid_field` naming the field), so a misspelt setting never
runs with a default. ARI is scored in the shared evaluation space, where the package always reports
Silhouette too, so `"metrics": ["ari"]` alone is refused; send both or neither.

Run IDs are reserved at submission, so the IDs shown while queued are the IDs of the
saved records. Each method runs through its existing `run_*_experiment` function with
those IDs.

### `GET /runs/{run_id}/status`

```json
{"run_id": "run-91bc…", "comparison_id": "cmp-7f3a…", "method": "spectral",
 "state": "running", "stage": "graph", "submitted_at": "2026-12-01T07:02:11Z",
 "started_at": "2026-12-01T07:02:12Z", "finished_at": null}
```

A QAOA status also carries `"noise"`: `ideal`, `gate`, `readout` or `gate_and_readout`, the
condition it was submitted with, and `"optimizer"`: `cobyla`, `spsa` or `adam` for an optimized run
(`null` for fixed angles), so paired runs can be told apart before their records exist (both
`null` for other methods). A submission may contain several optimized QAOA entries, one per
optimizer (and condition), to compare optimizers side by side.

The backend's stages are `subset`, `evaluation_space` and then the method name while its wrapper
runs. `error` is `null` unless the job ended before the package wrote a record (then `state` is
`failed`, `error` names the exception, and `GET /runs/{run_id}` answers `404 run_incomplete`).

`state` is one of `queued`, `running`, `completed`, `failed` or `lost`. These are
backend job states: the v1 record is written only when a run ends, so it cannot
describe a queued or running job. Once the state is `completed` or `failed`, the record
is authoritative. A `completed` run can still be **invalid**: read `validity` in the
record.

### `GET /runs/{run_id}`

The unchanged v1 record in `record`, plus links. Excerpt from a real K-Means run on
8 WDBC samples:

```json
{
  "run_id": "run-28e47b2af8324291b324188319953bfd",
  "state": "completed",
  "links": {
    "record.json": "/api/v1/runs/run-28e4…/exports/record.json",
    "summary.csv": "/api/v1/runs/run-28e4…/exports/summary.csv"
  },
  "record": {
    "schema_version": 1,
    "kind": "experiment",
    "run_id": "run-28e47b2af8324291b324188319953bfd",
    "sample_ids": ["852631", "862989", "864496", "869218", "88147202", "884948", "8912055", "925277"],
    "status": "completed",
    "failure_reason": null,
    "validity": {"valid": true, "reason": null},
    "outputs": {
      "solver": {"labels": [1, 0, 0, 0, 0, 1, 0, 0], "status": "completed",
                 "n_clusters": 2, "valid": true, "reason": null,
                 "objective_value": 57.767598395242096},
      "partition": {"valid": true, "observed_clusters": 2,
                    "cluster_sizes": {"0": 6, "1": 2}, "singleton_count": 0},
      "artifacts": {"files": ["input_features.csv", "record.csv", "summary.csv", "record.json"]}
    },
    "metrics": {"ari": {"value": 1.0, "reason": null},
                "silhouette": {"value": 0.4090333901407637, "reason": null}},
    "resources": {
      "total": {"objective_evaluations": null, "circuit_executions": 0, "shots": 0,
                "gradient_evaluations": 0},
      "unavailable": {"training": "scikit-learn does not expose total internal SSE evaluations across starts"}
    },
    "timing": {"boundary": "preprocessing_to_partition_v1",
               "end_to_end_seconds": 0.1327, "metrics_seconds": 0.0040}
  }
}
```

The same run when it fails or is invalid (both from the existing fixture runner):

```json
{"status": "failed", "failure_reason": "fixture_solver_failure",
 "validity": {"valid": false, "reason": "fixture_solver_failure"},
 "metrics": {"ari": {"value": null, "reason": "not_configured"},
             "silhouette": {"value": null, "reason": "not_configured"}}}
```

```json
{"status": "completed", "failure_reason": null,
 "validity": {"valid": false, "reason": "only_one_nonempty_group"}}
```

Rules for the frontend:

- Display `run_id` everywhere a run appears, and in exported file names.
- `metrics.*.value === null` means unavailable: show `reason`. Never render it as 0.
- `resources.*` counters can be `null` (unknown); show "unknown" with the matching
  `resources.unavailable` note, never 0.
- `outputs.artifacts.directory` (an absolute server path) is removed by the API;
  download through `links` only.
- The record's `outputs.evaluation` holds the reference labels used for ARI. The UI
  may show them only in result views, as reference data, never as a selectable input.

### `GET /runs`

Returns `summary_rows(records)` from `run_records.py`, which includes a `method` field
(`kmeans`, `spectral`, `qaoa`, or `fixture`, from `run_records.method_of`), one row per saved attempt
including failures, newest first, with `?limit=` (1–500, default 50) and `?cursor=` paging. The
body is the array of rows; when more rows exist, the `X-Next-Cursor` response header holds the
cursor for the next page. Each row
includes `run_id`, `status`, `valid`, `reason`, `end_to_end_seconds`,
`cluster_sizes`, `metric_ari`, `metric_ari_reason`, `metric_silhouette`,
`metric_silhouette_reason`, resource counters and `code_commit`.

### Exports

`GET /runs/{run_id}/exports/{file}` serves the files the runner already writes in
`results/<run-id>/`, unchanged: `record.json` (authoritative), `record.csv`,
`summary.csv`, `input_features.csv`. A run with no `record.json` is incomplete and its
exports return `404 run_incomplete`. The runner writes the absolute result directory into
both `record.json` and `record.csv`; the API removes it from both before serving them.

## Result bundles, browser receipts and retention (#76, #77)

The **browser owns experiment history** (#76). The server keeps a submission's outputs only in a
temporary application area (`QCLUSTER_RESULTS_DIR`, default `results/app_runs/`) until the browser
confirms it saved them, or until the retention period ends. Notebook studies, source datasets and
earlier result folders (for example `results/api/`) are outside this scope and never cleaned up.

### Ownership: the job token

`POST /runs` answers with `job_token` (64 hex digits) beside `comparison_id` and `runs`. It is an
HMAC of the comparison ID under a server secret (`<results dir>/_api/job_secret`, mode 0600), so
nothing per job is stored, and a retried submission with the same `Idempotency-Key` receives the
same token. Downloading the bundle and acknowledging receipt require the header
`X-Job-Token: <job_token>`; a missing or wrong token is `403 job_token_invalid`. Knowing or
guessing a run or comparison ID is not enough. Run and comparison status, run envelopes and exports
stay readable as before.

### `GET /comparisons/{comparison_id}/bundle`

Available once every run is `completed`, `failed` or `lost` (otherwise `409
comparison_not_finished`). The body is deterministic JSON (sorted keys, no whitespace, ASCII), so
the same files always give the same bytes; the header `X-Bundle-SHA256` is the SHA-256 of the body.

```json
{
  "kind": "qcluster_result_bundle", "bundle_version": 1, "api_version": "1",
  "comparison_id": "cmp-…", "submitted_at": "2026-12-04T10:00:00Z", "finished_at": "2026-12-04T10:00:09Z",
  "complete": true,
  "runs": [{
    "run_id": "run-…", "method": "kmeans", "noise": null, "optimizer": null, "representation": null,
    "state": "completed", "error": null, "submitted_at": "…", "started_at": "…", "finished_at": "…",
    "envelope": { "…": "exactly GET /runs/{run_id}" },
    "exports": {"record.csv": "…", "summary.csv": "…", "input_features.csv": "…"}
  }],
  "fits": {"pca-…": { "…": "the full fit record, as representation_fit.json" }}
}
```

A run that failed before writing a record, or was lost, has `envelope: null`, `exports: {}` and its
`error`; `complete` is then `false`. Nothing is fabricated. `record.json` is the envelope's
`record`; `representation_fit.json` is `fits[<pca_source_id>]`.

### `POST /comparisons/{comparison_id}/receipt`

Body `{"bundle_sha256": "<64 hex>"}`, header `X-Job-Token`. The server recomputes the digest of
the bundle it holds; only a match is a receipt (`409 bundle_mismatch` otherwise, for example after
an interrupted download). The answer is `{comparison_id, received_at, bundle_sha256, duplicate,
cleanup: {enabled, eligible}}`. Repeating it is harmless (`duplicate: true`), also after cleanup.

**The browser acknowledges only after its own storage transaction has committed** (#76): download
as text → check the length and SHA-256 against `X-Bundle-SHA256` → parse and validate the schema
→ write the bundle and the experiment in one IndexedDB transaction → wait for it to complete →
`POST …/receipt`. A quota error, blocked storage or an interrupted download stops before the
receipt, stays visible, and is retried from the start; nothing is confirmed early.

### Browser storage (#76)

The frontend keeps history in **IndexedDB** (`qcluster-lab` for live runs; `qcluster-lab-demonstration`
for fixture replays, never mixed). Store `experiments` holds one entry per submission: summary,
`status` (`pending` → `saved`, or `unavailable` with the server's reason), the `job_token` until
the receipt is confirmed, `receipt` (`pending`, `confirmed`, `failed`, `not_applicable`),
`last_error`, `bundle_sha256` and, for imports, `provenance`. Store `bundles` holds the bundle's
exact text and digest, checked again whenever it is read. A pending entry is written before the
results screen opens, so closing the tab never loses the job; the next visit resumes without
resubmitting. Entries from the earlier localStorage list are migrated once and fetched from the public
endpoints while the server still has them; missing ones are reported, never fabricated.

**Export / import.** One file per experiment: `{kind: "qcluster_experiment_export", export_version:
1, exported_at, exported_from, experiment (without its token), bundle_sha256, bundle_text}`. Import
checks the kind, version, mode (demonstrations only into fixture mode), the digest and the bundle
schema; it adds the experiment and its bundle in one transaction, records `provenance`
(`file_name`, `exported_at`, `exported_from`, `imported_at`), answers "already present" for the
same experiment and refuses a different experiment with the same ID. Deletion is explicit and
removes both records. History belongs to this browser profile and this site: clearing site data,
another browser or another address starts empty.

### Retention and cleanup

| Setting | Default | Meaning |
|---|---|---|
| `QCLUSTER_RETENTION_HOURS` | `168` (7 days) | How long finished, failed or lost runs are kept when no receipt arrives, counted from the last run's end (for a lost run, from when the server noticed) |
| `QCLUSTER_CLEANUP` | off | Deletion only happens when `1`/`true`/`on`. Off until the save-and-receipt flow is validated where the server runs |
| `QCLUSTER_CLEANUP_INTERVAL_SECONDS` | `300` | How often the cleanup pass runs |
| `QCLUSTER_TOMBSTONE_DAYS` | `30` | How long a removed submission is still explained, and its `Idempotency-Key` honoured |

A submission becomes eligible when **every** run is terminal and either a receipt was confirmed or
the retention period passed. Queued and running jobs are never removed. Cleanup deletes the run
folders and any representation fit no kept submission still references, then keeps a tombstone
`{reason: "received" | "expired", removed_at, received_at, bundle_sha256, run_ids}`. Until the
tombstone expires, the comparison, its runs and their exports answer `410 results_removed`, with
`error.details.reason`, instead of `404`; a submission retried with the same `Idempotency-Key`
returns the same comparison rather than running again. Comparisons written before #77 carry no
`managed` flag and are never removed.

`GET /comparisons/{id}` adds `retention: {cleanup_enabled, retention_hours, received_at,
expires_at}` for managed submissions, so a client can say when the server copy goes away.

A server restart marks queued or running jobs `lost` (never `failed`): their computation was
interrupted, no record exists, and their retention starts at the restart.

## Saved studies (#65)

Notebooks 05, 20, 21 and 22 save studies under `results/` (Git-ignored). They are not clustering
run records: the API reads them **read-only**, never reruns them, and reports what is there.

| Method and path | Purpose |
|---|---|
| `GET /studies` | `{"kinds": [{kind, title, description, notebook, folder, studies: [{study_id, kind, status, reason, saved_at, location, code_commit, artifacts}]}]}`; every kind is listed, with `studies: []` when nothing is saved |
| `GET /studies/{kind}/{study_id}` | The study: header (`study_id`, `status`, `reason`, `notebook`, `location`, `saved_at`, `code`, `versions`, `dataset_sha256`, `configuration`, `configuration_sha256`), `result` (per kind, below) and `artifacts: [{path, media_type, bytes, present}]` |
| `GET /studies/{kind}/{study_id}/artifacts/{path}` | One listed file: PNG served inline, JSON and CSV as attachments named `<study_id>-<path>` |

| `kind` | Notebook | Folder under `results/` | `result` holds |
|---|---|---|---|
| `full_feature_pca` | 20 | `full_feature_pca/` (`comparison.json`) | per *k*: classical captured variance and timing; per measured fit: status/reason, captured variance, projector distance, principal angles, pair-distance error, discovery/tomography shots and settings, postselection, simulator time |
| `zne` | 21 | `zne_experiments/study-*/` | per instance (`fixture`, `wdbc`): status/reason, run ID, exact ideal expectation, frozen angles and their source run, unmitigated vs ZNE bias, variance, MAE, RMSE, completed/paired seeds and shots, circuit stages per scale (gates, noise channels, executions), incomplete repeats |
| `pca_clustering` | 22 | `full_feature_pca_clustering/study-*/` (`study.json`) | attempt counts, cost accounting (PCA fitting and measurement separate from solvers), seeds, subsets, fit records, `paired_summary` rows (Silhouette, ARI, solver time; classical vs quantum medians and deltas), attempts that were not valid |
| `two_feature_pca` | 05 | `pca_comparison/` | the earlier two-feature study's summaries, labelled as such |
| `optimizer_comparison` | 16 | `optimizer_comparison/evaluation-*/` | per training condition and optimizer (COBYLA, SPSA, Adam): attempts, valid/invalid/failed, median Silhouette, ARI, optimizer time, circuit executions, shots, evaluations, exact expected cost and selected cost; every attempt with its run ID |

`status` is `completed`, `partial` (some fits or instances completed), `failed`, `incomplete` (an
expected file is missing, for example `study.json`, which Notebook 22 writes last) or `malformed`
(a file cannot be parsed or has the wrong kind or version); `reason` says which. Values that are
not saved are `null`, never invented. Artifacts come from an allow-list (Notebook 22: the paths in
its manifest, which are relative so a shared folder works on any machine, plus the runner's export
files beside each listed run record). Run records keep their v1 schema; the absolute
`outputs.artifacts.directory`, possibly another machine's, is removed from every served file. ZNE
results are expectation estimates, never cluster assignments; measured PCA subspaces are not
ordered classical axes. Where the server looks: `QCLUSTER_STUDIES_DIR` (default `results/`).

## Frontend/backend boundary

| Frontend (React, #25 and #26) | Backend (FastAPI, task to be created) | Python package (existing) |
|---|---|---|
| Forms, client-side limit checks, states, polling, rendering records, download links | Validates requests again, reserves run IDs, runs jobs, keeps job state, removes local paths, serves files | Loading, scaling, PCA, graphs, K-Means, spectral, QAOA, metrics, run records |
| Never computes clusters, metrics, projections or costs | Never reimplements algorithms; calls `run_*_experiment` | Has no HTTP or UI dependency |
| Talks to the API through one adapter module, so fixture responses (#25) and live responses (#26) are interchangeable | Returns only the shapes in this document | |

The fixture adapter in #25 returns the example payloads above (and invalid, failed,
empty and loading variants), and the UI marks fixture mode visibly ("Fixture data:
nothing is executed").

## Open decisions

These need team agreement. None of them is implemented, and the UI must not present
them as working.

1. **Backend owner and issue: resolved.** #39 implements the FastAPI endpoints in
   `app/backend/`; FastAPI is the optional `api` dependency group.
2. **QAOA as an experiment: resolved by #37.** `run_qaoa_experiment` saves QAOA runs
   as v1 records with timed stages, optimizer (training) and final-sampling resources,
   and the decoding summary under `outputs.qaoa`. Still open: the default QAOA subset
   size and settings (decision 6).
3. **Display projection.** Records store the representation's metadata, not its
   coordinates. Proposal: the backend computes a 2-D PCA of the shared evaluation
   space, labelled "display projection", as a separate field or endpoint. The
   alternative is adding coordinates to the record. Either way it must stay distinct
   from the clustering representation.
4. **Job state outside the record: implemented in #39.** The backend keeps its own job table
   (queued, running, stage), saved to disk. A job still queued or running when the server
   stops is reported `lost` on the next start, not `failed` with an invented reason.
   Cancellation is not supported by the runner.
5. **Comparison grouping.** v1 records have no comparison ID. #39 keeps the grouping in the
   backend's job table, so records stay unchanged; a run saved before that table (or copied
   from another server) has `comparison_id: null`. Storing it in `configuration` would need a
   small wrapper parameter and is still open.
6. **Default sizes.** Preset subset sizes (40 for classical methods; QAOA at most 20,
   perhaps 12 by default) and the evaluation fit population need agreement with the
   experiment owners.
7. **CSV upload.** Needs a general loader with the same validation and label-separation
   rules (which column is the ID, which is the reference) before it can be offered.
8. **QAOA answer-selection policy.** #16's lowest-cost two-group rule is still marked
   "to be agreed"; the results screen should show the policy name from the record.

## Review

To be reviewed with the backend and experiment-result contributors (Vorak-Tong for
#10, #11, #21–#23; Zorng for the data, PCA and application issues). Record
agreed changes here and keep unresolved items in [Open decisions](#open-decisions).
