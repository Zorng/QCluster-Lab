# Spectral clustering baseline

This is the implementation for [Issue #14](https://github.com/Zorng/QCluster-Lab/issues/14).
It follows the Ng–Jordan–Weiss (NJW) method described in the reports repository
(`reports/machine_learning/02_literature_review/02_clustering_and_similarity_graphs/`)
and uses the graph and solver contracts in [pipeline_interfaces.md](pipeline_interfaces.md).

| Part | Location |
|---|---|
| Code | `src/quantum_clustering/spectral.py` |
| Tests | `tests/test_spectral.py` |
| Settings | [configs/spectral_baseline.json](../configs/spectral_baseline.json) |
| Walkthrough | [07_spectral_clustering.ipynb](../notebooks/07_spectral_clustering.ipynb) |

## Method

Input: a `WeightedGraph` from #13 (or a fixture) with similarity weights `W`, `n` samples,
and the requested number of clusters `k` (2 for this project).

| Step | What is computed | Code |
|---|---|---|
| 1. Graph normalization | Degrees `d_i = Σ_j w_ij`; normalized affinity `M = D^{-1/2} W D^{-1/2}`. Equivalently `L_sym = I − M`. | `normalized_affinity` |
| 2. Eigenvector selection | The `r` eigenvectors of `M` with the **largest** eigenvalues (the smallest of `L_sym`), using dense `numpy.linalg.eigh`. `r = n_components`, default `k`. | `spectral_embedding` |
| 3. Row normalization | Each sample's row of the `(n, r)` matrix is scaled to unit Euclidean length. | `normalize_rows` |
| 4. Final clustering | The project's direct K-Means (`kmeans.fit_kmeans`, k-means++, seeded) on the normalized rows. | `fit_spectral` |

`fit_spectral(graph, config=...)` returns a `SpectralFit` with the `SolverResult`, the
selected eigenvalues, the next eigenvalue and the eigengap, the normalized rows, the
graph's component count, and the nested K-Means record. `solve_spectral` returns only the
`SolverResult`, matching the shared `Solver(graph)` protocol. `run_spectral_experiment`
records preprocessing, graph construction, and clustering as one versioned run, in the
same way as `run_kmeans_experiment`.

### Eigenvector sign and basis

An eigenvector is defined only up to sign, and when an eigenvalue repeats only its
**eigenspace** is defined, not a particular basis. The code flips each kept eigenvector so
its largest-magnitude entry is positive. This makes outputs reproducible, and the
clustering does not depend on it: an orthogonal rotation `U → UQ` of the kept vectors leaves
every row norm unchanged and rotates all normalized rows together. K-Means distances are
therefore unchanged. Comparisons with a reference use the projector `UUᵀ` and partitions up
to relabelling, not raw eigenvector entries.

## How it differs from direct K-Means and PCA

| | Direct K-Means (#21) | Spectral (this) | PCA (#3) | QAOA objective (#15) |
|---|---|---|---|---|
| Input | Feature coordinates | Similarity graph | Feature coordinates | Similarity graph |
| Eigen-decomposition of | — | `n × n` normalized similarity | `features × features` covariance | — |
| What is minimized | Within-cluster squared distance of coordinates | Within-cluster squared distance **in the spectral embedding** | — (finds directions of variance) | Cut + soft balance |

PCA can produce the coordinates **before** the graph is built. Spectral clustering works
**after** the graph. Spectral clustering's final K-Means step does not minimize the QAOA cost, so
`SolverResult.objective_value` is left `None`. The embedding-space K-Means cost is kept only
inside the nested K-Means record, with `cost_space = "row_normalized_spectral_embedding"`
and `optimizes_qaoa_objective = False`. The QAOA cost of a spectral partition can be computed
separately with the #15 functions for comparison.

## Degenerate inputs

Nothing is silently repaired: no edges are added and no samples are dropped.

| Case | Handling |
|---|---|
| Isolated vertex (degree 0) | `D^{-1/2}` is undefined. `on_isolated="fail"` (default) returns `status="completed"`, `labels=None`, `reason="isolated_vertices_degree_zero"`, and the isolated IDs. `"error"` raises `SpectralInputError`. |
| Disconnected graph | Allowed. Eigenvalue 1 repeats once per component and `n_graph_components` is recorded. If the kept eigenvalues are not separated from the next one (`eigengap <= 1e-8`), the basis inside that eigenspace is arbitrary and `eigenspace_ambiguous = True` is recorded. For example, three components with `k = 2` give eigenvalues `1, 1` and a next eigenvalue of `1`. |
| Zero embedding row (norm `<= 1e-12`) | Cannot be normalized. `on_zero_row="fail"` (default) returns an unlabeled result with `reason="zero_embedding_rows"` and the IDs. `"error"` raises. For a connected graph the leading eigenvector is proportional to `√d`, so this occurs only in degenerate eigenspaces. |
| Retained dimension | `n_components` (default `k`) must satisfy `1 <= r <= n` and is recorded as `retained_dimension`. |
| Small sample counts | `k <= n` is required (`ValueError` otherwise). `n = 2` with one edge gives two singleton groups. Fewer distinct embedding rows than `k` give K-Means's explained invalid output, `reason="insufficient_distinct_samples"`. |

These are well-formed outcomes, not crashes. As with direct K-Means, configuration and
precondition mistakes raise exceptions, and an experiment runner keeps backend failures as
failed records.

## Settings and seeds

`configs/spectral_baseline.json` holds the spectral settings, a candidate graph setting
(k-NN RBF, median-distance width, 10 neighbours, union) and a small WDBC demo subset. The
graph setting is a starting point for experiments, not a tuned choice. The only random step
is K-Means initialization: its `random_state` is recorded in `SpectralConfig.kmeans` and in
the run record's `seeds.kmeans_initialization`.

## Checks

```sh
python -m unittest tests.test_spectral -v
```

- **Reference agreement.** On two controlled graphs (a two-moons k-NN graph and noisy blocks),
  the partition equals scikit-learn's `SpectralClustering(affinity="precomputed")` and the
  generating groups, up to relabelling. Eigenvalues equal `1 − eig(L_sym)` from SciPy, and the
  eigenspace projector matches for `r = 1, 2, 4`.
- **Basis invariance.** Rotating the kept eigenvectors rotates the normalized rows identically.
  The sign convention and seeded results are deterministic.
- **Distinction.** On two rings spectral clustering recovers the rings and direct K-Means does
  not. The embedding has one row per sample, and no QAOA objective value is claimed.
- **Degenerate cases.** Isolated-vertex and zero-row policies (both `fail` and `error`); two- and
  three-component graphs, including eigenspace ambiguity; `n = 2`; too many clusters or
  components; too few distinct rows.
- **Contract.** IDs and order are preserved through `validate_solver_output`. Records are strict
  JSON. The config round-trips, and the committed config file loads. A full experiment
  record validates and reloads.
