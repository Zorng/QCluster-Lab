# QCluster Lab frontend (fixture mode)

The React interface from [Issue #25](https://github.com/Zorng/QCluster-Lab/issues/25), built on
the screens and API shapes in [docs/application_contract.md](../../docs/application_contract.md)
(Issue #24). **It runs in fixture mode only:** a submission is checked and serialized exactly as
it would be sent to the API, and then saved example records are replayed. **Nothing is executed.**
Live FastAPI integration is Issue #26 (backend: Issue #39).

## Run it

Needs Node.js 20 or newer. From this folder (`app/frontend/`):

```sh
npm install
npm run dev        # http://localhost:5173
npm test           # UI checks (Vitest + Testing Library)
npm run build      # type-check and production build into dist/
```

## What it shows

| Screen | Content and states |
|---|---|
| ① Dataset | Prepared WDBC with its real validation (rows, IDs, missing-value policy, checksum, reference column marked evaluation-only); a demo dataset that fails validation (row and column of the problem); CSV upload shown disabled as *planned* |
| ② Features | 30 features grouped mean / SE / worst, select all / clear, the diagnosis never offered; scaling and classical PCA; quantum PCA disabled as *demonstration only* |
| ③ Experiment | Presets, subset size and seed, methods, metrics, advanced graph / K-Means / QAOA settings; limits checked before sending (QAOA ≤ 20 samples, one qubit each); the Run button names how many runs it creates and cannot submit twice |
| ④ Runs | The submitted comparison polled through queued → running (with stage) → completed, invalid or failed, stopping when all finish or the view is left; saved runs including failed and invalid ones |
| Results | Run ID, status and validity reason, execution label (ideal simulation vs classical, hardware: no), cluster sizes, Silhouette and ARI or their unavailability reasons, each method's own cost marked not comparable, QAOA details (selected cost vs sampled mean cost, most frequent string, valid shots, policy), the labelled display projection with an optional reference overlay and a table view, resources with unknown counters, timing, provenance, configuration, exports; a side-by-side comparison that never averages runs |

## Fixtures

`src/fixtures/` holds **real pipeline output**, not invented results. Regenerate it from the
repository root (needs the project environment and the downloaded dataset):

```sh
.venv/bin/python app/frontend/scripts/export_fixtures.py
```

| File | Content |
|---|---|
| `exports.json` | The runner's saved `record.csv`, `summary.csv` and `input_features.csv` per run, paths removed; loaded only when a download is clicked |
| `runs.json` | Run envelopes: K-Means, spectral and QAOA on WDBC subsets with seeds 0 and 7 from `configs/end_to_end_comparison.json` (12 samples), plus one failed and one completed-but-invalid record from the synthetic fixture runner. Absolute server paths are removed, as the contract requires. Loaded lazily, as a separate chunk. |
| `dataset_validation.json` | The real WDBC checks, and the real loader error on a copy with one value removed |
| `capabilities.json`, `datasets.json`, `comparisons.json`, `run_summaries.json` | Contract responses built from the same data (`run_summaries.json` is `summary_rows` output, method included) |

The display projection in each envelope follows the contract's proposal (open decision 3): PCA-2
of the shared evaluation space with the package's own `fit_pca`, labelled as a display
projection.

Fixture behaviour, stated in the UI:

- A submission replays the saved comparison for subset seed 7 if you choose seed 7, otherwise
  seed 0, for the methods you selected. Each results page shows the settings the record was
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
| `src/api/index.ts` | The only place the client is chosen; #26 adds the live HTTP client here |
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
