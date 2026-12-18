# QCluster Lab backend (FastAPI)

The HTTP API from [Issue #39](https://github.com/Zorng/QCluster-Lab/issues/39), implementing
[docs/application_contract.md](../../docs/application_contract.md) (Issue #24). It is a thin layer
over the `quantum_clustering` package: every run goes through the existing
`run_kmeans_experiment`, `run_spectral_experiment` or `run_qaoa_experiment`, and a completed run is
returned as the unchanged v1 run record. The API reimplements no algorithm, metric or record format.
The React interface uses it in live mode (Issue #26): run this server, then `npm run dev:live` in
`app/frontend/` (see its README).

## Quick start

From the repository root, `./scripts/setup.sh` installs dependencies and `./scripts/start.sh` starts the frontend and backend together in live mode. See the [root setup guide](../../README.md) for prerequisites and troubleshooting. The commands below are alternatives for running services separately.

## Run it

From the repository root, with the project environment and the downloaded dataset (see
[data/README.md](../../data/README.md)):

```sh
uv pip install --python .venv/bin/python -e ".[api]"          # FastAPI, uvicorn, httpx2
.venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8000
```

Interactive documentation: http://localhost:8000/api/docs. Quick check:

```sh
curl localhost:8000/api/v1/capabilities
curl -X POST localhost:8000/api/v1/datasets/validate -H 'Content-Type: application/json' -d '{"dataset_id": "wdbc"}'
```

Settings (environment variables, all optional):

| Variable | Default | Meaning |
|---|---|---|
| `QCLUSTER_RESULTS_DIR` | `results/app_runs` | Temporary application storage: run folders, fits and the job table (git-ignored). `results/api` from earlier versions is left untouched |
| `QCLUSTER_RETENTION_HOURS` | `168` | How long finished runs are kept without a browser receipt (#77) |
| `QCLUSTER_CLEANUP` | off | Set `1` to delete received or expired submissions; off until the browser receipt flow is validated |
| `QCLUSTER_CLEANUP_INTERVAL_SECONDS` | `300` | How often the cleanup pass runs |
| `QCLUSTER_TOMBSTONE_DAYS` | `30` | How long removed submissions are explained (`410 results_removed`) |
| `QCLUSTER_WDBC_PATH` | the path in `configs/end_to_end_comparison.json` | The prepared WDBC file |
| `QCLUSTER_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Origins allowed to call the API (the Vite dev server) |
| `QCLUSTER_PROJECT_ROOT` | the repository | Where `configs/` is read from |
| `QCLUSTER_JOB_SECRET` | a file in the results folder | Secret the job tokens are derived from; set it where instances share no disk |

The frontend is hosted on a Hugging Face Space (see [deploy/huggingface/README.md](../../deploy/huggingface/README.md)).
When the API runs elsewhere (currently a teammate's machine, exposed through a tunnel), build the frontend
with `VITE_API_BASE` set to the tunnel's HTTPS address plus `/api/v1`, and add the Space's origin to
`QCLUSTER_CORS_ORIGINS`. If the tunnel address changes, rebuild the frontend.

## Saved notebook studies (#65)

`GET /api/v1/studies` reads saved notebook studies. Live PCA uses `POST /api/v1/runs`, and live ZNE
uses its own diagnostic endpoint. Put saved studies under `QCLUSTER_STUDIES_DIR` (default `results/`).

| Study | Notebook | Folder |
|---|---|---|
| Full-feature PCA subspaces | `20_full_feature_pca_comparison.ipynb` | `results/full_feature_pca/` |
| Zero-noise extrapolation | `21_zne_experiments.ipynb` | `results/zne_experiments/study-<id>/` (one folder per run) |
| Full-feature PCA through clustering (#61) | `22_full_feature_pca_clustering.ipynb` | `results/full_feature_pca_clustering/study-<id>/` |
| Earlier two-feature PCA study | `05_pca_comparison.ipynb` | `results/pca_comparison/` |
| QAOA optimizers (COBYLA, SPSA, Adam) | `16_optimizer_comparison.ipynb` | `results/optimizer_comparison/evaluation-<id>/` |

A study folder copied from another machine works as is: Notebook 22's `study.json` uses relative
paths, and the other machine's absolute paths inside run records are removed from every served file.
Missing or unreadable files are reported (`incomplete`, `malformed`), never filled in.
`qcluster_api/studies.py` is the reader; the format is documented in the contract.

## Quantum-assisted PCA runs (#71)

A run can use the measured (quantum-assisted) PCA preset `wdbc_full_feature_v1`: the representation is
fitted on **all** WDBC rows and 30 features (z-score, *k* = 2 or 4, the server's fixed budget from
`configs/full_feature_pca.json`), then the selected subset is clustered. Request, limits, job stages
and results are in the contract ("Quantum-assisted PCA runs"). The fit is made once per submission
(`<results dir>/fits/<id>.json`, with its full measurement cost) and reused by that submission's runs;
a failed reconstruction fails the runs with the reason, never falling back to classical PCA.

The `wdbc_selected_features_v1` preset also accepts a list of named WDBC features with z-score
scaling and one to four retained components. At least two selected columns must have nonzero
variance, and the retained dimension must be smaller than that effective feature count. With
`pca_method: "compare"`, the classical and measured fits use the same selected features and all
WDBC rows. Both branches evaluate Silhouette on all 30 original z-scored features. The subset and
measurement seeds are recorded separately. See the [application contract](../../docs/application_contract.md#selected-feature-pca).

Verification run (2026-12-04; Apple M2, macOS 26.6, Python 3.11.18, PennyLane 0.45.1, NumPy 2.4.6,
SciPy 1.17.1): WDBC subset 8 samples (seed 4801), measurement seed 7, K-Means + spectral + QAOA (p = 1,
COBYLA 80 evaluations, 1,024 final shots).

| k | Fit | Measurement work | Downstream | Submission |
|---|---|---|---|---|
| 2 | completed, 0.33 s on 569 × 30 | 1,048,576 discovery + 1,990,656 tomography shots (115,604 accepted), 243 settings | all valid; Silhouette 0.300, ARI 0.495 | 1.3 s |
| 4 | completed, 0.29 s on 569 × 30 | same budget (234,649 accepted) | all valid; Silhouette 0.300, ARI 0.495 | 1.3 s |

The accepted-shot counts equal those of the #61 study's fits with the same seed (made on Windows),
so the live route reproduces the study's measured fits.

## Tests

```sh
.venv/bin/python -m unittest discover -s app/backend/tests -v
```

The backend tests run offline, mostly using small files in the WDBC format. They cover the documented
shapes, request validation (reference column, unknown features,
misspelt fields), every limit, noise rules, idempotency, job states (queued → running → completed or
failed, and lost after a restart), failed and invalid records, paging, exports and path hiding.
`test_studies.py` reads `tests/fixtures/studies/`: trimmed copies of real Notebook 05/20/21/22 exports
plus derived failed / missing / malformed cases. Rebuild them after re-running the notebooks with
`.venv/bin/python app/backend/scripts/make_study_fixtures.py` (then
`.venv/bin/python app/frontend/scripts/export_study_fixtures.py` for fixture mode).

## How it works

| File | Role |
|---|---|
| `qcluster_api/app.py` | Routes and the contract's single error shape |
| `qcluster_api/requests.py` | Validates a `POST /runs` body into run plans: builds the package's own config objects (their errors become 422s) and re-checks the contract's limits |
| `qcluster_api/jobs.py` | Job table (saved as JSON after every change), idempotency keys, and the worker |
| `qcluster_api/contract.py` | Response shapes (capabilities, validation, envelope, display projection, path scrubbing), shared with `app/frontend/scripts/export_fixtures.py` so fixture mode matches the live API |

- **Run IDs are reserved at submission** and passed to the wrapper, so the ID shown while a run is
  queued is the ID of its saved record and its exports.
- **One worker thread** runs jobs in submission order. Runs are CPU-bound simulations; one at a time
  keeps PennyLane and scikit-learn free of shared-state surprises.
- **Stages** are the steps the backend knows: `subset`, `evaluation_space`, then the method name
  while its wrapper runs (the wrappers do not report finer stages).
- **Lost, not failed:** a job still queued or running when the server stops has no record. On the
  next start it is reported as `lost`, never as failed with an invented reason.
- **Failed runs:** an error inside a method's pipeline is recorded by the package's runner as a
  failed v1 record (`failure_reason`). An error before the wrapper writes anything leaves no record;
  the status shows `state: failed` and `error`, and `GET /runs/{id}` answers `404 run_incomplete`.
- **Noise (#49):** rates and the readout calibration come from `configs/noise_experiments.json`; a
  request only says which models to use. The readout calibration's first *n* rows are used for *n*
  qubits.
- **Metrics:** Silhouette and ARI are scored in a z-score space fitted on all rows of the selected
  features, without labels. ARI needs that space, where the package always reports Silhouette too,
  so "ARI only" is refused (`422`) rather than silently scoring both.
- **Paths:** run IDs must match `run-<32 hex>` and exports come from a fixed list, so no request
  can name another file. The absolute results directory is removed from `record.json` (response and
  export) and from every exported file.

## ZNE diagnostics (#83)

`POST /api/v1/diagnostics/zne` (`Idempotency-Key`) with `{"source_run_id": "run-…", "repeats": 30}`
queues a frozen-parameter ZNE diagnostic of a completed QAOA run (at most 8 qubits, 600 gates at
scale 5; the preset is `configs/zne_experiments.json`). If the server no longer holds the run, send
the browser's saved bundle as `source_bundle: {text, sha256}`. `GET /api/v1/diagnostics/{id}` returns
its state, stage and record (`<results dir>/<zne-id>/diagnostic.json`). Contract:
`docs/application_contract.md`, *Frozen-parameter ZNE diagnostics (#83)*.

