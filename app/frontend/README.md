# QCluster Lab frontend

The React interface from [Issue #25](https://github.com/Zorng/QCluster-Lab/issues/25), built on
the screens and API shapes in [docs/application_contract.md](../../docs/application_contract.md)
(Issue #24). It runs in one of two clearly labelled modes:

- **Fixture mode** (the default for `npm run dev`): a submission is checked and serialized exactly as
  it would be sent to the API, then saved example records are replayed. **Nothing is executed.**
- **Live mode** (Issue #26, `npm run dev:live`): the same screens talk to the FastAPI backend
  ([app/backend](../backend/README.md), Issue #39), which runs the Python package and saves real
  run records. The header's compact **Live** indicator replaces **Fixture** (each expands into its
  explanation), next to a **Simulation** indicator.

## Quick start

From the repository root, `./scripts/setup.sh` installs dependencies and `./scripts/start.sh` starts the frontend and backend together in live mode. See the [root setup guide](../../README.md) for prerequisites and troubleshooting. The commands below are alternatives for running services separately.

## Run it

Needs Node.js 20 or newer. From this folder (`app/frontend/`):

```sh
npm install
npm run dev        # http://localhost:5173
npm test           # UI checks (Vitest + Testing Library)
npm run build      # type-check and production build into dist/
```

### Live mode: frontend + backend

Two terminals. Backend, from the repository root (needs the downloaded WDBC data, see
[data/README.md](../../data/README.md)):

```sh
uv pip install --python .venv/bin/python -e ".[api]"
.venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8000
```

Frontend, from `app/frontend/`:

```sh
npm run dev:live   # http://localhost:5173, API calls go to /api and are proxied to :8000
```

The Vite dev server forwards `/api` to the backend, so the browser sees one origin (no CORS).
Point it elsewhere with `QCLUSTER_API_PROXY=http://host:port npm run dev:live`. If the backend is
not running, the screens say so and show the command above. `npm run build:live` builds the live
app; serve it behind the same `/api` path, or set `VITE_API_BASE` to the API's full URL.

### Quantum-assisted PCA (#72)

With a capable live backend, choose input columns in **Data** and select a PCA method in
**Representation**. Classical PCA fits the chosen columns on the clustering subset. Quantum-assisted
PCA fits them on all 569 WDBC rows, with z-score scaling and a separate measurement seed. The
historical all-feature preset keeps 2 or 4 components. A named feature subset needs at least two
nonconstant features and can keep up to four components, fewer than the effective feature count.
The resource preview shows the planned measurement budget for the selected panel.

Runs show the real `representation fit` stage; results add a
**Representation** tab with the fit's population, settings and its own cost (discovery and tomography
shots, rejected shots included, and fit time), separate from the solver, and a
`representation_fit.json` download. A failed reconstruction is shown as a failure; nothing switches to
classical PCA. Fixture mode replays a real live run at k = 2 and 4
(`src/fixtures/quantum_pca_runs.json`, built by `scripts/export_quantum_pca_fixtures.py`). With a backend
running, `npm test` (live variables set) also submits one through the UI and compares the exported fit
record with the one saved on the server.

Limitations:

- The measured and paired modes use WDBC, z-score scaling, and the server's fixed shot budget per
  measurement setting. The number of tomography settings depends on the feature panel.
- The measurement is an ideal **simulation** on this machine, not quantum hardware; fit times are
  simulator times. One fit per submission; a new submission makes a new fit (no reuse across
  submissions).
- A reconstruction can be unresolved (for example at *k* = 4 on some data); the runs then fail with
  that reason rather than falling back to classical PCA.
- Fixture mode can replay only what was saved from a real run: K-Means, spectral and QAOA (COBYLA,
  ideal) at *k* = 2 and 4 on an 8-sample subset. Other settings are refused with a reason, and the
  replayed records keep their own settings (shown on each results page).

### Classical versus quantum-assisted PCA (#78)

**Compare classical and quantum-assisted PCA** fits both representations on the same z-scored
columns and all 569 WDBC rows. Every chosen method runs on both representations with the same
sample IDs, seeds, budgets, and graph bandwidth. Review lists both branches and the run count (at
most 12). A live comparison on selected features evaluates Silhouette in the full 30-feature
z-scored space. ARI uses diagnosis labels after clustering. Results show the **representation comparison** first, with each fit charged once: captured
variance, fit time, discovery and tomography shots (rejected included), and a basis-invariant subspace
agreement with principal angles. Then **clustering on each representation**, grouped by method:
Silhouette, ARI, validity, cluster sizes, and time to partition. A failed measured fit appears as *no
result*, never replaced by the classical one. Fixture mode replays real live comparisons at k = 2
and 4 (`scripts/export_pca_comparison_fixtures.py`).

The comparison chart, table, and run detail use the same recorded time to partition, including
shared setup attributed to the run. Measured PCA fit time is listed separately. An expected-cost
shift from ideal is shown only when the graph, sample order, frozen angles and source, QAOA
settings, and final sampling match an ideal reference in the comparison.

### Live ZNE diagnostics (#83, #84)

Open a completed QAOA result and select **Apply ZNE**. Review the source run and frozen
angles, then select **Run ZNE diagnostic**. The API checks the saved graph, objective and angles before
queuing a job. The current preset allows up to 8 qubits, 600 gates at the largest scale, and 1–30
repeats. It uses synthetic gate depolarization with readout noise off. Each repeat gives the
unmitigated baseline 3,072 shots and the ZNE estimate 1,024 shots at each of scales 1, 3 and 5.

The result shows each sampled scale and the extrapolated estimate. Bias, sample variance and error
use paired repeats and the exact ideal simulator expectation as the evaluation reference. Variance
requires at least two pairs. The view reports failed scales, discarded shots, and simulator attempts
and gate counts separately. The source assignment, Silhouette and ARI remain unchanged.

**Experiment history → Experiments** retains live diagnostics. **Export ZNE bundle** saves the verified
browser-owned bundle, including the original record and full-precision seeds. The app can resubmit a
browser-saved source if the server removed its copy. Fixture mode only replays existing diagnostic
records at the saved repeat count. Notebook 21 outputs remain under **Saved studies**.

For live acceptance, run `npm run test:live -- -t "live ZNE controls"` with `QCLUSTER_API_URL` and
`QCLUSTER_RESULTS_DIR` pointed to a test backend. The test runs 4 and 8 qubits in order, compares the
UI and export against the backend's numerical record, and verifies the source file is unchanged.
For cleanup verification, start that backend with `QCLUSTER_CLEANUP=1` and
`QCLUSTER_CLEANUP_INTERVAL_SECONDS=1`, then set `QCLUSTER_CLEANUP_API_URL` to the same test API URL.

### Saved studies (#65)

**Experiment history → Saved studies** shows what notebooks 05, 20, 21 and 22 saved: the full-feature PCA
subspaces, ZNE, the PCA → clustering comparison (#61) and, clearly labelled, the earlier two-feature
study. It is read-only, with status, IDs, configuration, figures and downloads; missing or malformed
files are shown as such. In live mode the backend reads them from `results/` (see
[app/backend/README.md](../backend/README.md#saved-notebook-studies-65) for where each folder goes);
fixture mode uses trimmed copies of real exports (`src/fixtures/studies.json`, built by
`scripts/export_study_fixtures.py`), and the dev "Worst case" data set adds failed, missing and
malformed studies.

### Acceptance check against a real backend (#26)

`src/live.test.tsx` clicks through the UI (Small QAOA preset: K-Means, spectral, QAOA on 12 samples)
against a running backend, then checks that run IDs, the submitted configuration, assignments,
metrics, the displayed values and all four exports agree with the record files the backend saved.
These live tests are part of the standard `npm test` too: with the variables set, plain `npm test`
runs them with everything else (the test setup lets jsdom read downloaded blobs). A second test opens
every saved study through the UI and checks statuses and files against the study folder; start the backend with `QCLUSTER_STUDIES_DIR=app/backend/tests/fixtures/studies/real` and pass
the same absolute path as `QCLUSTER_STUDIES_DIR` to `npm run test:live`. Each test is skipped unless its variables are set:

```sh
QCLUSTER_RESULTS_DIR=/tmp/qc-live .venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8765   # repo root
QCLUSTER_API_URL=http://127.0.0.1:8765/api/v1 QCLUSTER_RESULTS_DIR=/tmp/qc-live npm run test:live                         # app/frontend
# Browser storage after server cleanup (#76, #77): a second backend with cleanup on
QCLUSTER_RESULTS_DIR=/tmp/qc-clean QCLUSTER_CLEANUP=1 QCLUSTER_CLEANUP_INTERVAL_SECONDS=1 .venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8001   # repo root
QCLUSTER_CLEANUP_API_URL=http://127.0.0.1:8001/api/v1 QCLUSTER_CLEANUP_RESULTS_DIR=/tmp/qc-clean npm run test:live                 # app/frontend
```

## Look and layout

A sidebar app shell (New experiment, Experiment history, Settings and recent experiments; a drawer on
phones) built with Tailwind CSS v4
and shadcn/ui components (`src/components/ui/`, Radix primitives), lucide icons and the Fira Sans /
Fira Code fonts. The design tokens (colours, cluster palette, radii) are CSS variables in
`src/styles.css`; every text colour pair meets WCAG AA. Results open with a plain-language summary
sentence, four headline numbers and tabs (Overview, QAOA, Circuit, Noise, Resources, Provenance).

**Circuit tab.** The QAOA circuit the run simulated, drawn as the simulator executed it: H on every
qubit, then per layer one IsingZZ(2γJᵢⱼ) per pair with Jᵢⱼ = (λ − wᵢⱼ)/2 and RX(2β) on every qubit,
then measurement. With gate noise, each ZZ is drawn as CNOT · RZ · CNOT with every depolarizing
channel where it acts; readout error is marked on the measurement. `src/state/circuit.ts` rebuilds
it from the run's own record (`outputs.graph.weights`, `configuration.qaoa.penalty`, depth and the
θ final sampling used), and refuses to draw (with the reason) if the record is incomplete or
disagrees with its own resource counts.

How it is checked: `scripts/check_circuits.py` (also run by `export_fixtures.py`) rebuilds every
QAOA fixture run from the record alone, re-simulates it with the package's `QAOAObjective` and
requires the expectation the record saved, then stores the operations PennyLane queued in
`src/state/circuit_reference.json`. `circuit.test.ts` requires the browser's operation list to be
identical (names, qubits, parameters to 12 decimals) for every run: ideal, gate, readout and
gate + readout, at 8 and 12 qubits.

**Settings page.** Kept in this browser only (`localStorage`), never sent to the server:
- Display: theme (system, light, dark), decimals for scores and angles (2–4), reduced motion.
- Run defaults: scaling, PCA components, K-Means starts and seed, QAOA depth, penalty, seed, shots,
  optimizer, budget and starting angle. A new experiment form starts from them; presets still set
  their own subset, seed and methods. Stored values are checked on load, and anything invalid falls
  back to the built-in default.

## The guided experiment pipeline

A new experiment is configured as one connected pipeline:

**Data → Preprocessing → Representation → Clustering → Review & run → Results**

- **Stepper.** Each stage shows its status in words and an icon (complete, needs review, has a
  problem, current, not started). Back / Continue move one stage; any stage already reached can be
  reopened from the stepper or the summary.
- **Inputs, settings, expected output.** Each stage states what comes in (the previous stage's
  expected output), its settings, and what it is expected to produce, for example
  "569 samples × 30 features → 2 measured components (simulated)". Expected outputs are marked
  *expected · not computed yet*; computed values appear only under Results.
- **Compact summary.** Beside every stage (folded to one line on narrow screens), each line opening its
  stage; *Start over* resets the settings and leaves submitted experiments in the history.
- **Review flags.** Continue confirms a stage against everything before it. If an earlier stage
  changes afterwards, later stages are marked *needs review* and Run stays disabled until they are
  continued through again. Completed results never change: Results says the settings changed since.
- **Constraints early.** Validation messages appear in the stage where they can be fixed, and Continue
  names the first one. Choosing QAOA shows its sample limit at once (20, or 8 with noise), and the
  noise-limit shortcut is offered in Clustering.
- **Review & run.** Every stage's settings and expected output with Edit links, the list of runs to
  queue, the exact request body (expandable), and Run (one submission, idempotent).
- **Results, grouped by experiment.** Progress while running; then the comparison comes first
  (K-Means → spectral clustering → QAOA columns), with each run's details (circuit, resources,
  provenance, exports) one click away and *Back to the comparison*.

**Experiment history** is owned by the browser (#76): IndexedDB keeps every experiment submitted or
imported here and, once its runs finish, its complete result bundle (records, exports, fits). Results
then open, compare and export **without the backend**. The order is fixed by the contract (#77):
download → check the SHA-256 and schema → commit one IndexedDB transaction → acknowledge receipt, so
the server may delete its temporary copy only after the browser really has it. A results page and
each history entry say which copy is shown and what is missing (still running, not saved yet with the
reason and *Retry*, saved, server told, or unavailable because the server removed or never had it).
*Export* writes one self-contained file, *Import* validates it (digest, schema, mode) and never
overwrites another experiment, *Delete* asks twice. Fixture replays are kept as *demonstrations* in
a separate database. History is per browser and site: clearing site data empties it. *All saved
runs* lists what the server still holds, and *Saved studies* the notebooks' saved studies.

| Stage | Content and states |
|---|---|
| Data | Prepared WDBC with its real validation (rows, IDs, missing-value policy, checksum, reference column marked evaluation-only); a demo dataset that fails validation (row and column of the problem); CSV upload shown disabled as *planned*; 30 features grouped mean / SE / worst, select all / clear, the diagnosis never offered |
| Preprocessing | z-score or range scaling |
| Representation | Scaled features, classical PCA, measured PCA, or a paired comparison when supported |
| Clustering | Presets, subset and seed, methods, metrics, graph and solver settings. QAOA conditions include ideal, gate noise, readout noise, and both. Copy angles from the latest optimized ideal run or enter them manually. |
| Review & run | Configuration and planned runs from the request that will be submitted. Shows what's blocking Run. |
| Results | The comparison (never averaged), then per run: summary sentence, status and validity reason, execution label, cluster sizes, Silhouette and ARI or their unavailability reasons, each method's own cost marked not comparable, QAOA details, display projection, circuit, noise model, representation fit, resources and timing, provenance and exports |

## Structure

| Path | Role |
|---|---|
| `src/api/types.ts` | Contract types and the `ApiClient` interface |
| `src/api/fixtureClient.ts` | Fixture adapter: the contract's server-side checks (limits, reference column, unknown features, planned capabilities), idempotency keys, status steps, exports |
| `src/api/index.ts` | The only place the client is chosen: fixture by default, live with `--mode live` |
| `src/api/httpClient.ts` | Live adapter (#26): the same interface over `fetch`. Server errors become `ApiError` with the contract's code and field; an unreachable server is a plain error, so a retry reuses the same Idempotency-Key |
| `src/state/form.ts` | Defaults, presets, validation and serialization to the `POST /runs` body |
| `src/state/experiment.ts` | The pipeline's stages: which settings each owns, status, review flags, expected outputs, the summary |
| `src/state/history.ts` | Reads the pre-#76 localStorage list once, to migrate it |
| `src/storage/experiments.ts` | IndexedDB store: experiments and bundles, transactional save, validation, export / import / delete |
| `src/storage/sync.ts` | Save-then-acknowledge flow, reconnecting pending jobs, migration, and a client that serves a stored bundle offline |
| `src/state/usePolling.ts` | Polling that stops when runs finish or the view unmounts |
| `src/screens/`, `src/components/` | Screens and shared pieces (status in words, unavailable metrics with reasons) |

## Checks

`npm test` runs 49 checks:

- form serialization;
- validation rules, including the QAOA limit and the reference column;
- the fixture adapter's errors, idempotency and status transitions;
- unavailable values kept null with reasons;
- polling stop rules;
- a full workflow that submits once on a double click and shows the honest labels.

Accessibility: every control has a label, and groups use fieldsets with legends. Errors are announced and linked to their fields, and status changes are announced. Focus outlines are visible. State is shown in words and icons, never colour alone. The projection uses both shape and colour and has a table view, and the layout works on narrow screens.
