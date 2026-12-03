# Quantum Assisted Clustering: development

This repository contains the shared implementation for Quantum Assisted Clustering. The separate project reports and literature reviews are maintained in the [reports repository](https://github.com/Zorng/QC-ML_QuantumAssistedClustering). Reusable algorithms belong in `src/quantum_clustering/`, independently of the interface and notebooks. The [end-to-end WDBC comparison](docs/end_to_end_comparison.md) runs direct K-Means, spectral clustering, and simulated QAOA.

## Set up the repository

Clone the repository and enter its root directory:

```sh
git clone https://github.com/Zorng/QCluster-Lab.git
cd QCluster-Lab
```

`QCluster-Lab` is the default local folder name; another name, such as `dev_imp`, also works. No particular location or sibling-directory arrangement is required. All paths and commands below are relative to the repository root. Open that root as your editor workspace, rather than opening only the notebooks directory or the reports repository.

Python 3.10 or newer is required. The shell commands below are for macOS/Linux; Windows environments use `.venv\Scripts\python.exe` instead of `.venv/bin/python`. From the repository root, create an isolated environment, install the package and notebook tools, and register its kernel:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[notebook]'
.venv/bin/python -m ipykernel install --user --name qcluster-lab --display-name 'Python (QCluster Lab)'
```

Installing dependencies requires internet access. Kernel registration is per user and machine and is not stored in Git. Virtual environments are not portable. If the checkout moves, recreate `.venv` at the new location, reinstall the dependencies, and re-register the kernel using the commands above; re-registering alone does not repair old executable paths. In the editor, select **Python (QCluster Lab)** as the notebook kernel; reload the editor if it does not appear. In a notebook cell, run `import sys; print(sys.executable)` and check that the path points to this repository's `.venv/bin/python`.

## Prepare the dataset

Download the public UCI file once into the ignored raw-data directory and compare its checksum with [data/README.md](data/README.md):

```sh
mkdir -p data/raw
curl -fL https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data -o data/raw/wdbc.data
shasum -a 256 data/raw/wdbc.data
```

Run the offline tests and open the notebook using the project environment:

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/jupyter lab notebooks/01_data_preparation.ipynb
# Then open notebooks/02_preprocessing.ipynb and notebooks/03_classical_pca.ipynb.
```

After the download, the notebooks read the local file and can run offline. Notebook 01 includes an optional active-kernel installation cell; leave it disabled for offline reruns. The notebooks use pandas for label-free exploratory summaries; notebook 02 compares scaling statistics, and notebook 03 shows classical PCA and an unreduced baseline. The data guide records source attribution, the expected checksum, schema, scaling policies, and the proposed label-free handoff. The preprocessing notebook exports its fitted settings and scaled coordinates to the ignored results directory. Dataset files under `data/raw/` and `data/private/` are ignored. Add only intentional small fixtures with documented provenance.

## Contributing

Create focused branches from an updated `main` using `<work-area>/<GitHub issue number>`, for example `data-and-preprocessing/1`. Use the issue number from the repository where the work is tracked; qualify cross-repository issue links with the repository name.

| Directory | Purpose |
| --- | --- |
| `src/quantum_clustering/` | Reusable data processing and future algorithms. |
| `notebooks/` | Reproducible exploration using reusable package functions. |
| `data/` | Provenance and small documented fixtures; raw data remains untracked. |
| `tests/` | Offline correctness checks. |
| `configs/`, `results/` | Experiment configurations and ignored generated run artifacts. |
| `docs/`, `app/` | Technical documentation and future application interface. |

The [pipeline interfaces](docs/pipeline_interfaces.md) define the inputs and
outputs shared by graph builders, objectives, optimizers, and solvers. Open
[notebook 10](notebooks/10_pipeline_interfaces.ipynb) for a walkthrough using
synthetic data.

The experiment runner saves v1 records for fixtures, K-Means, spectral
clustering, and QAOA. Open [notebook 14](notebooks/14_experiment_runner.ipynb)
to see the synthetic runner demo and JSON/CSV exports. The
[run-record guide](docs/run_records.md) explains file contents, timing, resource
counts, and how failed and invalid attempts are recorded.

## Two-feature quantum PCA demonstration

Install the optional simulator dependency in the project environment with `.venv/bin/python -m pip install -e '.[notebook,quantum]'`. Open `notebooks/04_quantum_pca.ipynb` after setup. It uses a classically constructed covariance operator and ideal finite-shot simulation, not density-matrix exponentiation or hardware. It reconstructs an axis from measured tomography and records unresolved cases; it does not establish quantum advantage. See [the design](docs/quantum_pca_design.md) for assumptions, resource accounting, and limitations. The end-to-end WDBC comparison uses classical PCA.

## Compare PCA representations

After installing the notebook and quantum extras, open `notebooks/05_pca_comparison.ipynb`. It runs a small, label-free synthetic comparison and optionally the downloaded WDBC subset using `configs/pca_comparison.json`. Both methods use the same two features, fit population, and scaler; per-seed results, timings, provenance, descriptive summaries, and a static comparison figure are written to ignored `results/pca_comparison/`. This walkthrough compares PCA representations and records classical simulator timing.

## Direct K-Means baseline

Open [notebooks/11_kmeans_baseline.ipynb](notebooks/11_kmeans_baseline.ipynb) for a
step-by-step example using actual K-Means on four synthetic points and optionally
the local WDBC data. The core installation includes scikit-learn; reinstall the
editable package after pulling dependency changes. Settings are explicit in
[configs/kmeans_baseline.json](configs/kmeans_baseline.json). The baseline accepts
feature coordinates or PCA scores, records actual cluster sizes and timings,
and saves valid, invalid, and failed attempts through the shared runner.
Read [docs/kmeans_baseline.md](docs/kmeans_baseline.md) for input/output contracts,
cost interpretation, seed/repetition policy, and label separation. This notebook
requires the notebook extra, but no quantum dependency.

## Clustering evaluation

Open [notebooks/12_clustering_evaluation.ipynb](notebooks/12_clustering_evaluation.ipynb)
to calculate primary Silhouette in shared scaled original features and external
ARI using separate diagnosis labels. The functions align IDs, explain unavailable
scores, report actual cluster sizes, and retain invalid/failed attempts. The same
evaluation space can score unreduced and PCA-based K-Means runs. Runtime comes
from the existing runner, with metric time kept separate. Read
[docs/clustering_evaluation.md](docs/clustering_evaluation.md) for conventions and
the explicit handling of degenerate partitions/reference populations. DBI and
resampling stability remain deferred.

## Similarity graphs

Open [notebooks/06_similarity_graphs.ipynb](notebooks/06_similarity_graphs.ipynb)
to turn scaled features or PCA scores into a weighted similarity graph for the
spectral baseline and the QAOA objective. Three reviewed constructions are
available: a full RBF graph and k-nearest-neighbour RBF graphs symmetrized by
union or mutual neighbourhood. The kernel width is fixed or set by the label-free
median-distance rule and is always recorded. Candidate settings are in
[configs/similarity_graphs.json](configs/similarity_graphs.json). Read
[docs/similarity_graphs.md](docs/similarity_graphs.md) for the contract,
diagonal/tie/duplicate rules, and the isolated-vertex and disconnected-graph policy.
No diagnosis labels enter construction or tuning.

## Spectral clustering baseline

Open [notebooks/07_spectral_clustering.ipynb](notebooks/07_spectral_clustering.ipynb)
to cluster a similarity graph with the Ng-Jordan-Weiss method: degree-normalized
affinity, the leading eigenvectors, unit-length rows, then the direct K-Means step.
It agrees with scikit-learn's spectral clustering on controlled graphs and returns the
shared `SolverResult` with sample IDs preserved. Isolated vertices and zero embedding
rows return an explained unlabeled result; disconnected graphs and ambiguous
eigenspaces are recorded. Settings are in
[configs/spectral_baseline.json](configs/spectral_baseline.json). Read
[docs/spectral_baseline.md](docs/spectral_baseline.md) for how it differs from PCA and
direct K-Means. It is a comparison baseline and does not optimize the QAOA objective.

## QAOA optimizer adapter checks

Open [notebooks/13_optimizer_checks.ipynb](notebooks/13_optimizer_checks.ipynb) for
COBYLA, first-order SPSA, and Adam development checks. Adapters use the shared
objective/result contracts with explicit settings, fresh state, strict work-unit
budgets, and recorded evaluations/circuits/shots. A small NumPy three-qubit fixture
verifies Adam's gate-wise parameter-shift gradient for shared angles. The core
installation includes SciPy and PennyLane's built-in Adam. Reinstall the core
package after pulling dependency changes. Read
[docs/optimizer_protocol.md](docs/optimizer_protocol.md) and
[configs/optimizer_checks.json](configs/optimizer_checks.json) before changing
settings. The [QAOA circuit from Issue #16](docs/qaoa_circuit.md) uses these
adapters in ideal simulation. Issue #37 records optimizer training and final
sampling separately through `run_qaoa_experiment`.

## Graph objective and Ising mapping

Open [notebooks/08_graph_objective.ipynb](notebooks/08_graph_objective.ipynb) to see
the clustering cost that QAOA minimizes: the similarity cut (each edge counted once)
plus a soft group-size penalty. The notebook expands it into a QUBO and a Pauli-Z
Ising Hamiltonian with the constants retained, and checks that all three agree for
every assignment of tiny graphs. Exact enumeration (at most 20 vertices) reports the
unconstrained optimum, including single-group answers, separately from the best
two-group partition. Read [docs/graph_objective.md](docs/graph_objective.md) for the
bit, spin, and pair conventions. No penalty value is chosen here.

## QAOA circuit and decoding

Open [notebooks/09_qaoa_circuit.ipynb](notebooks/09_qaoa_circuit.ipynb) to see the QAOA
circuit for the graph objective: Hadamards, then per layer `IsingZZ(2γJ_ij)` cost gates
and `RX(2β)` mixer gates. The notebook checks the circuit against a direct matrix
calculation, connects it to the COBYLA, SPSA, and Adam adapters, and turns measured
bit strings into a clustering. The selected answer is the lowest-cost sampled
partition with two nonempty groups; if none is sampled, the result is reported as
invalid. Expected cost, selected cost, and the most frequent string are reported
separately, and so are training and final-sampling resources. Read
[docs/qaoa_circuit.md](docs/qaoa_circuit.md) for the conventions and policy. Results
are ideal simulations unless a run is given a `QAOANoise` model (gate depolarization and/or
IBM-calibrated readout errors, frozen angles, ≤ 8 qubits; see [docs/noise_protocol.md](docs/noise_protocol.md)); nothing runs on hardware. `run_qaoa_experiment` saves a QAOA
run as the same v1 run record as the K-Means and spectral baselines, with training and
final-sampling resources and the decoding summary.

## Application contract

[docs/application_contract.md](docs/application_contract.md) proposes the screens of
the planned React interface and the HTTP API it would use with a FastAPI backend. It
reuses the v1 run record and its exports, separates supported, planned, and
demonstration-only options, and lists simulation limits and open decisions. The
fixture-mode interface implements its shapes; the backend (Issue #39) and live
integration (Issue #26) are still to come.

## End-to-end comparison

Open [notebooks/15_end_to_end_comparison.ipynb](notebooks/15_end_to_end_comparison.ipynb)
after downloading the dataset. It runs direct K-Means, spectral clustering, and QAOA on
the same label-free 12-sample WDBC subsets, with the same representation and shared
evaluation space, using the settings in
[configs/end_to_end_comparison.json](configs/end_to_end_comparison.json). Every attempt
is saved as a v1 run record under ignored `results/end_to_end_comparison/`, and QAOA's
selected cost is compared with the exact optimum of its objective. The configured
QAOA run uses COBYLA with exact training expectations and finite-shot final sampling.
The optimizer comparison across COBYLA, SPSA, and Adam remains separate work.
The untuned settings and small subsets make these ideal simulation results
descriptive. Read [docs/end_to_end_comparison.md](docs/end_to_end_comparison.md)
for the design and results.

## Application interface (fixture mode)

The React interface lives in [app/frontend](app/frontend/README.md). It follows the
screens and API shapes of [docs/application_contract.md](docs/application_contract.md)
and currently runs in **fixture mode**: requests are checked and serialized, then saved
example records from the real pipeline are replayed; nothing is executed. Run it with
`npm install && npm run dev` in `app/frontend/`. Connecting it to the backend below is Issue #26.

## Application backend (FastAPI)

[app/backend](app/backend/README.md) implements the contract's HTTP API (Issue #39) as a thin layer
over this package: runs go through `run_kmeans_experiment`, `run_spectral_experiment` and
`run_qaoa_experiment` (ideal or noisy), and completed runs are returned as unchanged v1 records.
Install the `api` extra and start it with
`.venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8000`;
test it with `.venv/bin/python -m unittest discover -s app/backend/tests`.

The full-feature PCA representation study is described in [docs/full_feature_quantum_pca.md](docs/full_feature_quantum_pca.md) and run by `notebooks/20_full_feature_pca_comparison.ipynb`. Its two- and four-dimensional measured subspaces are compared against classical PCA on the same scaled 30 features; the earlier two-feature validation remains separate.
