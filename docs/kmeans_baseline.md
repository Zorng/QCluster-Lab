# Direct K-Means baseline

This implements [Issue #21](https://github.com/Zorng/QCluster-Lab/issues/21).
Open [11_kmeans_baseline.ipynb](../notebooks/11_kmeans_baseline.ipynb) using the
project environment and run the cells in order. The synthetic example works
offline. The optional WDBC example uses the downloaded file described in
[the data guide](../data/README.md). Install with `python -m pip install -e ".[notebook]"`
using that environment's Python.

## Input and output

`fit_kmeans(features, config=KMeansConfig(...))` accepts the existing label-free
`FeatureData`: an n-by-d finite numeric matrix, unique sample IDs in row order,
and unique feature names in column order. Raw coordinates, scaled coordinates,
and PCA scores use the same contract. It fits directly to those coordinates.
There is no graph, Laplacian, or spectral embedding in this baseline.

The returned `KMeansFit` contains a shared `SolverResult`, returned centers,
actual cluster sizes in cluster-number order, distinct-row count, selected fit's
iteration count, warnings, and timings. `to_dict()` produces JSON-safe metadata.
Use `solve_kmeans` when a component only requires `SolverResult`, for example
`partial(solve_kmeans, config=config)` as a `FeatureSolver`.

The cost is the sum, over input rows, of squared Euclidean distances to each
row's assigned returned center. It is minimized. The implementation independently
checks this sum against the backend's `inertia_`. This cost is specific to the
input representation: changing scaling or PCA dimension changes its meaning.
Do not compare raw, scaled, and reduced-space costs as evidence of better
clustering, or equate this cost with a graph-cut/QAOA objective. Later common-space
Silhouette and external-label ARI evaluation should use the shared evaluation protocol.

## Explicit settings

[configs/kmeans_baseline.json](../configs/kmeans_baseline.json) supplies the notebook
settings. `KMeansConfig` supplies identical algorithm defaults for Python callers.
These are proposed reproducible baseline settings, rather than tuned optima.

| Setting | Value and meaning |
|---|---|
| `n_clusters` | 2 requested groups; no diagnosis is consulted. |
| `init` | `k-means++`; scikit-learn's greedy variant. |
| `n_init` | 10 initializations within one fit, selecting the smallest inertia. |
| `random_state` | 42; explicit initialization seed. |
| `max_iter` | 300 iterations per initialization. |
| `tol` | 0.0001 convergence tolerance. |
| `algorithm` | `lloyd`. |
| `n_threads` | 1 numerical worker thread, limited during the fit with threadpoolctl. |

The backend uses `copy_x=True`. The [official KMeans documentation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
defines these settings and the returned attributes. In particular, its K-Means++
uses greedy candidate selection; it is not the vanilla algorithm of the original
paper. Ten initializations are **one recorded fit**, not ten independent run records.
For independent repetitions, call the runner with predetermined different seeds
and retain every record. Reproducibility also requires matching data, versions,
and numerical environment; an integer seed alone does not promise identical
results across machines and library versions.

`n_iter_best_init` covers the selected initialization only. The library does not
expose total internal SSE evaluations across all starts, so that count is null
with a reason. Classical shots, circuits, and gradient evaluations are known zero.
Reaching `max_iter` is recorded as reaching the limit or stopping on the last
iteration; it does not prove nonconvergence. Returned centers can differ from the
means of final reassigned groups after early stopping, so the cost check uses the
actual returned centers and labels rather than recomputing new centers.

## Invalid inputs and outputs

- Invalid group counts (noninteger, below 2, or exceeding the sample count),
  malformed shapes/IDs, nonfinite values, and unsupported settings raise explicit
  precondition errors. The minimum group count follows the project's solver contract.
- Repeated coordinates with different IDs are retained as separate observations.
  If fewer than k distinct rows remain, no fit runs: the result is completed but
  invalid with reason `insufficient_distinct_samples`, no labels, and no cost.
  The requested k is never silently reduced.
- If a fit returns fewer than k occupied groups, its actual sizes (including
  zeros), cost, warning, and invalid reason are retained.
- Ordinary backend failures or inconsistent/nonfinite output become failed solver
  results, with no invented successful cost. The runner saves invalid and failed
  attempts. A failure before the backend, such as fitting a scaler to all-constant
  features, is a preprocessing failure rather than a valid K-Means partition.

Cluster IDs are names, not diagnoses. The controlled four-point test compares
pairwise group membership, so swapping cluster numbers does not change correctness.
Its two vertical pairs have centers (0, 0.5) and (4, 4.5), and total squared-distance
cost 1. These are synthetic correctness checks, not breast-cancer project findings.

## Saved experiments and timing

```python
from quantum_clustering.kmeans import KMeansConfig, run_kmeans_experiment

record = run_kmeans_experiment(
    selected_features, dataset={"id": "your-dataset", "subset_seed": 42},
    config=KMeansConfig(random_state=42), scaling="zscore", pca_components=2,
    project_root=project_root,
)
```

The example fits the scaler and PCA on the selected **unlabeled** rows, then fits
K-Means. This is an explicit demonstration policy. Coordinate the final fitting
population with preprocessing owners before comparisons. For already prepared
coordinates, leave `scaling=None` and `pca_components=None` (the defaults), supply
`representation_metadata` with their provenance, and include measured reusable
setup through `shared_setup_seconds` where appropriate. No scaler/PCA is silently
fitted in that case. Quantum PCA scores can use this same label-free contract;
their fitting resources must also be accounted for in the broader comparison.

`fit_seconds` measures backend `.fit()` only. `total_seconds` includes the direct
adapter's validation and cost/output checks. The runner's end-to-end timer includes
optional scaler/PCA fitting, adapter work, and local tracking, plus any supplied
shared setup; loading, provenance, metrics, exports, and plotting remain outside
that timer. See [run_records.md](run_records.md). The record includes IDs, input
checksum, ordered features, fitted preprocessing metadata, complete settings,
actual output, code identity, and backend versions. JSON and CSV are written to a
fresh ignored results directory. Silhouette/ARI remain unconfigured by default.
Issue #22 adds optional `evaluation_space` and `evaluation_labels` to the runner
wrapper; see [clustering_evaluation.md](clustering_evaluation.md). These are used
after fitting; no diagnosis is accepted by the fitting function or used for tuning.

The notebook's eight-sample WDBC subset is a smoke demonstration, not a final
sample-size decision, repeated benchmark, or comparison with quantum clustering.
