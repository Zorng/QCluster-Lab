# QCluster Lab frontend

The React interface from [Issue #25](https://github.com/Zorng/QCluster-Lab/issues/25), built on
the screens and API shapes in [docs/application_contract.md](../../docs/application_contract.md)
(Issue #24). It runs in one of two clearly labelled modes:

- **Fixture mode** (the default for `npm run dev`): a submission is checked and serialized exactly as
  it would be sent to the API, then saved example records are replayed. **Nothing is executed.**
- **Live mode** (Issue #26, `npm run dev:live`): the same screens talk to the FastAPI backend
  ([app/backend](../backend/README.md), Issue #39), which runs the Python package and saves real
  run records. A green "Live" banner and badge replace the fixture ones.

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

When the backend supports it (capability `quantum_pca`), **Features → Reduction** offers
*Quantum-assisted PCA*: retained dimensions 2 or 4 and a measurement seed, using the server's bounded
preset (#71). The screen explains that the representation is **fitted on the full dataset** (all 569
samples × 30 features, z-score, simulated measurement) while the methods **cluster the subset** chosen
on the Experiment screen; unsupported combinations (a feature subset, range scaling, other dimensions)
are named before submission. Runs show the real `representation fit` stage; results add a
**Representation** tab with the fit's population, settings and its own cost (discovery and tomography
shots, rejected shots included, and fit time), separate from the solver, and a
`representation_fit.json` download. A failed reconstruction is shown as a failure; nothing switches to
classical PCA. Fixture mode replays a real live run at k = 2 and 4
(`src/fixtures/quantum_pca_runs.json`, built by `scripts/export_quantum_pca_fixtures.py`). With a backend
running, `npm test` (live variables set) also submits one through the UI and compares the exported fit
record with the one saved on the server.

Limitations:

- One bounded preset: WDBC only, all 30 features, z-score, *k* = 2 or 4, and the server's fixed
  measurement budget. Other datasets, feature subsets, dimensions or budgets are refused before
  submission (and again by the server).
- The measurement is an ideal **simulation** on this machine, not quantum hardware; fit times are
  simulator times. One fit per submission; a new submission makes a new fit (no reuse across
  submissions).
- A reconstruction can be unresolved (for example at *k* = 4 on some data); the runs then fail with
  that reason rather than falling back to classical PCA.
- Fixture mode can replay only what was saved from a real run: K-Means, spectral and QAOA (COBYLA,
  ideal) at *k* = 2 and 4 on an 8-sample subset. Other settings are refused with a reason, and the
  replayed records keep their own settings (shown on each results page).
- Live ZNE remains a saved study only.

### Saved studies (#65)

**Saved studies** in the sidebar shows what notebooks 05, 20, 21 and 22 saved: the full-feature PCA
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
```

## Look and layout

A sidebar app shell (workflow steps and recent runs; a drawer on phones) built with Tailwind CSS v4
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

## What it shows

| Screen | Content and states |
|---|---|
| ① Dataset | Prepared WDBC with its real validation (rows, IDs, missing-value policy, checksum, reference column marked evaluation-only); a demo dataset that fails validation (row and column of the problem); CSV upload shown disabled as *planned* |
| ② Features | 30 features grouped mean / SE / worst, select all / clear, the diagnosis never offered; scaling and classical PCA; quantum PCA disabled as *demonstration only* |
| ③ Experiment | Presets, subset size and seed, methods, metrics, advanced graph / K-Means / QAOA settings; limits checked before sending (QAOA ≤ 20 samples, one qubit each); QAOA conditions (ideal, gate noise, readout noise, both: #49), each one paired run at the same frozen angles and seed, with a button that copies the angles of the latest optimized ideal QAOA run; noise needs frozen angles and ≤ 8 samples; the Run button names how many runs it creates and cannot submit twice |
| ④ Runs | The submitted comparison polled through queued → running (with stage) → completed, invalid or failed, stopping when all finish or the view is left; saved runs including failed and invalid ones |
| Results | Summary sentence, run ID, status and validity reason, execution label (ideal simulation vs classical, hardware: no), cluster sizes, Silhouette and ARI or their unavailability reasons, each method's own cost marked not comparable, QAOA details (selected cost vs sampled mean cost, most frequent string, valid shots, policy), the labelled display projection with an optional reference overlay and a table view, resources with unknown counters, timing, provenance, configuration, exports; a side-by-side comparison that never averages runs. Noisy runs add the noise model (gate rates, per-wire readout errors and their source), the frozen angles and their source run, and the exact expected cost under that noise; a noise comparison shows each condition's shift from ideal at the same angles |

## Fixtures

`src/fixtures/` holds **real pipeline output**, not invented results. Regenerate it from the
repository root (needs the project environment and the downloaded dataset):

```sh
.venv/bin/python app/frontend/scripts/export_fixtures.py
```

| File | Content |
|---|---|
| `exports.json` | The runner's saved `record.csv`, `summary.csv` and `input_features.csv` per run, paths removed; loaded only when a download is clicked |
| `runs.json` | Run envelopes: K-Means, spectral and QAOA on WDBC subsets with seeds 0 and 7 from `configs/end_to_end_comparison.json` (12 samples), the noise study from `configs/noise_experiments.json` (8 samples, seed 4801: one optimized ideal QAOA run, then its angles frozen under ideal, gate, readout and gate + readout noise), plus one failed and one completed-but-invalid record from the synthetic fixture runner. Absolute server paths are removed, as the contract requires. Loaded lazily, as a separate chunk. |
| `dataset_validation.json` | The real WDBC checks, and the real loader error on a copy with one value removed |
| `capabilities.json`, `datasets.json`, `comparisons.json`, `run_summaries.json` | Contract responses built from the same data (`run_summaries.json` is `summary_rows` output, method included) |

The display projection in each envelope follows the contract's proposal (open decision 3): PCA-2
of the shared evaluation space with the package's own `fit_pca`, labelled as a display
projection.

Fixture behaviour, stated in the UI:

- A submission replays the saved comparison for subset seed 7 if you choose seed 7, otherwise
  seed 0, for the methods you selected. A frozen-angle or noisy QAOA request replays the noise
  study, each entry matched to the saved run with the same noise models.
- A request the saved examples cannot answer (for example noise in the "One" data set, or K-Means
  together with frozen-angle QAOA, whose saved study is a different subset) is refused with
  `422 no_fixture_example` naming the entries. It is never replayed as an empty or partial comparison. Each results page shows the settings the record was
  really produced with.
- Each status poll moves a replayed run one step: queued, then running at its last recorded
  stage, then its saved outcome.
- All four exports download: `record.json` is the envelope's record, and the three CSV files
  are the runner's own saved files. The absolute server directory is removed from all of them.

## Worst-case data (dev only)

`npm run dev` shows a small switch at the bottom of the page: **Demo data / Worst case / Empty /
One / 1,000 runs** (also `?data=worst` etc. in the URL). It swaps the fixture data set at the API
adapter, never the components, and production builds leave it out. The worst case
(`src/fixtures/scenarios.ts`) mixes realistic extremes: a real K-Means run on all 569 samples, a
long exception message with a server path, scikit-learn's one-label message, a negative ARI, an
11/1 split, a deep QAOA run with 17 million shots and a 1.5-hour runtime, the maximum seed, no git
information, a method this UI does not know yet, a lost run, 300 validation problems and a long
dataset name. `src/breakUi.test.tsx` keeps these as regression tests.

## Structure

| Path | Role |
|---|---|
| `src/api/types.ts` | Contract types and the `ApiClient` interface |
| `src/api/fixtureClient.ts` | Fixture adapter: the contract's server-side checks (limits, reference column, unknown features, planned capabilities), idempotency keys, status steps, exports |
| `src/api/index.ts` | The only place the client is chosen: fixture by default, live with `--mode live` |
| `src/api/httpClient.ts` | Live adapter (#26): the same interface over `fetch`. Server errors become `ApiError` with the contract's code and field; an unreachable server is a plain error, so a retry reuses the same Idempotency-Key |
| `src/state/form.ts` | Defaults, presets, validation and serialization to the `POST /runs` body |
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
