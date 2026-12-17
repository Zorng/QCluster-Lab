# QCluster Lab

QCluster Lab explores clustering with classical methods and simulated quantum-assisted methods. It includes WDBC data preparation, classical and quantum-assisted PCA, K-Means, spectral clustering, QAOA, evaluation and an interactive application. Quantum experiments run in simulation; the application is a research tool, not a clinical diagnostic system.

## Disclosure of AI usage

The students acknowledge the use of ChatGPT and Codex  to help with the study and research on components of the pipeline which enable the comprehension to draft ideas on literature review, transform drafted ideas and understanding with academic tone and grammar checked, as reference mapper so team member can work in parallel without concerning about conflicting reference order. The prompts used are “Please help me understand this paper.”, “Why does the unitary operator U appear if it is an eigenvalue of a transformation that rotates vectors?”, “Explain the main ideas in simple words.”, “Help summarize keys findings”, “map references ordering”, “Please help review my understanding and express it academically”. The output from these prompts was used to build understanding of components of the pipeline on the application level (how it works and why it may fit in the project), help with writing report in academic tone. For the code, AI assisted only with documentation of the design of the pipeline to make it reproducible, improvement on methods that was written for testing pipeline to make it safe to be called via backend service with exception handling, unite testing and integration testing to catch regression, explain tool of library, improve the graph produced in notebook. The students wrote the core code, and reviewed, tested and verified all AI-assisted parts.
While the students acknowledge the usage of AI, the students maintain that they, Lim Ieangzorng, Tong Vorak and Sao Sethavathanak , are the sole creators of this work and take full responsibility for the content therein, as outlined in CADT policies.


## Local setup

Clone the repository and open its root as your editor workspace:

```sh
git clone https://github.com/Zorng/QCluster-Lab.git
cd QCluster-Lab
```

The folder may have any name or location. The setup and launcher commands in this section are for macOS and Linux and run from the repository root. You need Python 3.10 or newer, Node.js 20.19+ or 22.12+ (Node 21 is unsupported), npm and internet access for setup.

Install or update the project environment and frontend dependencies:

```sh
./scripts/setup.sh
```

The script creates or reuses `.venv`, installs the Python package with its notebook, quantum and API extras, and installs the locked frontend dependencies. It downloads the public WDBC dataset only when missing and verifies its checksum. An existing file with a different checksum is not overwritten; see the [data guide](data/README.md).

Start both services in live mode:

```sh
./scripts/start.sh
```

Open **http://127.0.0.1:5173/**. The backend API runs at **http://127.0.0.1:8000/**. Press Ctrl+C in the terminal to stop both services. The launcher uses these local ports and reports a conflict if either is occupied; it does not stop other applications. Live mode requires the backend to remain running. The interface also has a separate fixture mode for replaying examples without executing algorithms.

## Notebooks and tests

From the repository root, launch Jupyter with the project environment. On macOS and Linux, use the following command.

```sh
.venv/bin/jupyter lab
```

On Windows, use PowerShell from the repository root. If the environment is already set up, start at the last command.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook,quantum]"
.\.venv\Scripts\python.exe scripts/setup_data.py
.\.venv\Scripts\python.exe -m jupyterlab
```

Select the `.venv` Python interpreter as the notebook kernel. If your editor requires a named kernel, use that interpreter to run `-m ipykernel install --user --name qcluster-lab --display-name "Python (QCluster Lab)"`. Registration is per user. If the checkout moves, recreate `.venv`, rerun setup and register the kernel again.

For offline package tests, run `.venv/bin/python -m unittest discover -s tests -v` on macOS or Linux, or `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` on Windows.

### Research notebook modes

Notebooks 15, 16, 18, 19, 20, 22, and 23 open in `preview` mode. Preview shows the planned settings or work. Set `mode = "fresh"` to execute an experiment, or set `mode = "saved"` and supply the requested file or directory to read existing results. Planning estimates and saved results are labeled in the notebooks. Notebooks 17 and 21 run small fixtures by default. Their WDBC cases require an explicit source.

Generated files are stored under the ignored `results/` directory.

| Notebook | Output or replay location |
|---|---|
| [19 · Final evaluation](notebooks/19_final_evaluation.ipynb) | `results/final_evaluation/review-*/` |
| [20 · PCA subspaces](notebooks/20_full_feature_pca_comparison.ipynb) | Fresh runs use `results/selected_feature_pca/study-*/comparison.json`. The historical comparison is `results/full_feature_pca/comparison.json`. |
| [21 · ZNE](notebooks/21_zne_experiments.ipynb) | `results/zne_experiments/study-*/` |
| [22 · PCA through clustering](notebooks/22_full_feature_pca_clustering.ipynb) | `results/full_feature_pca_clustering/study-*/study.json` for the default run and `results/selected_feature_pca_clustering/study-*/study.json` for a named selection. |
| [23 · Extended benchmark](notebooks/23_extended_benchmark.ipynb) | `results/extended_benchmark/study-*/` |

## Project layout

- `src/quantum_clustering/`: reusable pipeline and experiment code.
- `app/`: frontend and API; see the [frontend](app/frontend/README.md) and [backend](app/backend/README.md) guides for individual-service options.
- `notebooks/` and `configs/`: experiments and their settings.
- `data/`, `results/` and `tests/`: data documentation, ignored generated artifacts and checks.
- `docs/`: design, experimental protocols and reproduction details, including the [full-feature PCA study](docs/full_feature_quantum_pca.md) and [run-record guide](docs/run_records.md).

Raw data and generated results are not tracked. Record configuration, sample IDs, seeds, run IDs and software versions when reporting experiments.
