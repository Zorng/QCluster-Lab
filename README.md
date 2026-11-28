# Quantum Assisted Clustering: development

This directory is the implementation workspace for the shared Quantum Assisted Clustering project. The separate machine learning and quantum computing reports and their literature reviews live in the sibling `QC-ML_project` repository. This scaffold does not yet provide a runnable implementation.

The project scope includes classical and quantum PCA, similarity graphs, QAOA-based two-cluster assignments, and evaluation. The application, experiments, and both reports are intended to use the same implementation and results. Keep reusable algorithms in `src/quantum_clustering/` independent of the application interface.

| Directory | Purpose |
| --- | --- |
| `app/` | Interactive application and presentation layer. |
| `src/quantum_clustering/` | Reusable data processing, algorithms, and evaluation code. |
| `configs/` | Experiment and application configurations. |
| `data/` | Data metadata and intentional small fixtures with documented provenance. Raw and private data stay out of version control. |
| `tests/` | Correctness and integration checks. |
| `results/` | Generated run artifacts, excluded from version control. |
| `docs/` | Technical design and reproduction instructions; report and literature prose belongs in `QC-ML_project`. |

When experiments are implemented, record each run's identifier, development commit, configuration, and random seeds with its artifacts so that results used in both reports can be traced and reproduced. Record dataset provenance, preprocessing, software versions, and execution conditions as applicable. Add only small, intentional fixtures with documented provenance; keep raw and private datasets in the ignored `data/raw/` and `data/private/` directories.
