# Similarity graph construction

This implements [Issue #13](https://github.com/Zorng/QCluster-Lab/issues/13).
The code is in `src/quantum_clustering/graphs.py`, checks are in
`tests/test_graphs.py`, the walkthrough is
[06_similarity_graphs.ipynb](../notebooks/06_similarity_graphs.ipynb), and the
candidate settings are in [configs/similarity_graphs.json](../configs/similarity_graphs.json).
It builds on the shared `WeightedGraph`/`GraphBuilder` contract from
[pipeline_interfaces.md](pipeline_interfaces.md) (#10) and accepts the scaled or
PCA `FeatureData` produced by #2 and #3. No new dependency is needed.

## Input and output

`build_similarity_graph(representation, config, *, representation_metadata=None)`

| | Contract |
|---|---|
| Input | Existing label-free `FeatureData`: unique sample IDs, ordered feature names, finite numeric `X` with at least two rows. Raw, scaled, and PCA coordinates are all accepted; nonfinite values are rejected by `validate_representation`. |
| `config` | `GraphConfig`: every setting explicit, JSON round-trippable through `to_dict()`/`from_dict()`. Unknown keys are rejected. |
| `representation_metadata` | Optional JSON object recorded verbatim, e.g. `{"scaler": scaler.to_dict(), "pca": pca.to_dict()}`. It is stored, never used in the computation. |
| Output | `WeightedGraph`: `sample_ids` identical to the input in the same order; `weights[i, j]` is the similarity of `sample_ids[i]` and `sample_ids[j]`; `construction` is the metadata described below. |

`make_graph_builder(config)` returns a callable satisfying the shared
`GraphBuilder(representation) -> WeightedGraph` protocol, for use by solvers and
the experiment runner.

## Reviewed constructions

The reports' literature review (clustering and similarity graphs) proposes an RBF
similarity and asks to compare a full graph with a documented symmetrized
neighbourhood graph. Exactly those three choices are implemented:

| `kind` | Candidate pairs | Typical effect |
|---|---|---|
| `full_rbf` | Every distinct pair. | Dense; always connected unless weights underflow. Reflects global scale, blurs curved structure. |
| `knn_rbf` + `union` | j is among i's k nearest **or** i among j's. | Sparse, local; every vertex keeps at least k edges before underflow. |
| `knn_rbf` + `mutual` | j is among i's k nearest **and** vice versa. | Sparser; removes hub-like links, but can isolate vertices or split the graph. |

All kinds weight a candidate pair with

    w_ij = exp(-d_ij^2 / (2 sigma^2)),   d_ij = Euclidean distance,   i != j

and set every other entry to 0. Weights therefore lie in [0, 1]: identical
coordinates give 1 and similarity decreases with distance. **Distances are never
stored as weights**, so a larger weight always means "more similar". This matters
for #15: a positive similarity weight in the cut objective penalises separating
similar samples; it is not a distance-weighted MaxCut.

Nearest neighbours use the same Euclidean distances, so kNN graphs depend on
scaling and PCA exactly as the RBF does. The k-NN graph and the RBF kernel share
one distance; there is no separate "connectivity" mode with unit weights.

## Settings and validation

| Setting | Allowed values | Notes |
|---|---|---|
| `kind` | `full_rbf` (default), `knn_rbf` | |
| `sigma` | positive finite number, or `"median_pairwise_distance"` (default) | The rule is resolved from the coordinates: median Euclidean distance over pairs i < j, **excluding zero distances** so duplicates cannot force a zero width. Undefined (error) when all points coincide. The resolved number is recorded as `construction["sigma"]`, with `sigma_source`. |
| `n_neighbors` | integer k with 1 <= k <= n - 1 | Required for `knn_rbf`, must be `None` for `full_rbf`. The upper bound is checked at build time against n. |
| `symmetrization` | `union`, `mutual` | Required for `knn_rbf`, must be `None` for `full_rbf`. |
| `on_isolated`, `on_disconnected` | `record` (default), `error` | See handling policy. |

Booleans, NaN/inf, zero or negative widths, non-integer neighbour counts,
unknown kinds/policies and unknown keys all raise `ValueError`.
Coordinates whose squared differences overflow are rejected with a request to
rescale rather than producing infinite distances.

The median rule is a standard, label-free scale heuristic, not a tuned optimum.
The values in `configs/similarity_graphs.json` (median width, k = 3) are
reviewed starting candidates for comparison, not selected settings. Any
later tuning must use label-free criteria; diagnoses are evaluation-only.

## Diagonal, symmetry and numerical conventions

* **Diagonal:** always exactly 0 (no self-loops), as required by `WeightedGraph`.
  The RBF would give 1 on the diagonal; it is removed explicitly, so degrees
  count only connections to other samples.
* **Exact symmetry:** squared distances are computed row by row from coordinate
  differences (avoiding the `|a|^2 + |b|^2 - 2ab` expansion, which can produce small
  negative values) and the upper triangle is mirrored, so `d[i, j] == d[j, i]`
  bit-for-bit. Both symmetrization rules preserve this.
* **Underflow:** for distances far beyond sigma, `exp` returns exactly 0. Such
  candidate pairs are not edges; their count is reported as
  `construction_counts.n_underflow_pairs`, so an "absent" edge is never mistaken
  for a construction rule.

## Handling policy for edge cases

| Case | Policy |
|---|---|
| Duplicate coordinates with distinct IDs | Both samples retained; their similarity is exactly 1; counted in `n_duplicate_pairs`; excluded from the median-width rule. |
| Ties at the k-th neighbour distance | **All** tied points are included (`include_all_tied_at_kth_distance`). The result is invariant to row order; a list can exceed k. `neighbour_list_sizes` records min/max list length and how many vertices were extended by ties. Ties are exact float comparisons on exactly symmetric distances. |
| Disconnected graph | Always recorded (`n_components`, `component_sizes`). With `on_disconnected="error"`, `GraphConnectivityError` is raised carrying the diagnostics. |
| Isolated vertex (degree 0) | Always recorded (`isolated_sample_ids`). With `on_isolated="error"`, `GraphConnectivityError` is raised. |
| All points identical | Median width is undefined (error); a fixed width gives a complete graph with weight 1. |

Edges are never added and samples are never dropped to "repair" connectivity.
Disconnection can be real structure or an over-sparse setting; the default
`record` policy keeps both cases visible, consistent with #10, which leaves
suitability to the solver task. A spectral method needing positive degrees (#14)
can set `on_isolated="error"` or inspect the diagnostics.

## Metadata (`WeightedGraph.construction`)

Building is deterministic (no random numbers), so the same input and
configuration always yield identical weights and metadata. The record contains:

| Key | Content |
|---|---|
| `builder`, `builder_version` | Function name and version 1. |
| `config` | `GraphConfig.to_dict()`, including the unresolved `sigma` rule. |
| `representation` | Feature names, sample and feature counts, optional caller metadata. |
| `distance`, `similarity`, `diagonal` | `euclidean`, the RBF formula, `zero_no_self_loops`. |
| `sigma`, `sigma_source` | The numeric width used; `fixed` or `median_pairwise_distance`. |
| `neighbour_tie_policy` | Tie rule for kNN, `null` for full graphs. |
| `labels_used` | Always `false`. |
| `construction_counts` | Candidate pairs, underflow pairs, duplicate pairs, neighbour-list sizes. |
| `diagnostics` | `graph_diagnostics(graph)`: vertices, edges, density, components, component sizes, isolated IDs, degree min/max/mean. |

Sample IDs live on the graph itself (`graph.sample_ids`) rather than being
duplicated in the metadata.

## Label separation

The builder accepts only `FeatureData`; passing `EvaluationLabels` is rejected.
Its signature has no label argument, the configuration has no label field, the
median width uses only coordinates, and `labels_used` is recorded as `false`.
The notebook's synthetic "moons" generator returns group labels, which are
discarded before graph construction.

## Helpers

`pairwise_squared_distances`, `median_pairwise_distance`, `rbf_similarity`,
`knn_mask`, `connected_components` and `graph_diagnostics` are public so the
spectral baseline (#14) and the objective (#15) can reuse the same conventions.

## Checks

`python -m unittest tests.test_graphs -v` covers:

* hand-computed full, union and mutual graphs on points 0, 1, 3 with sigma = 1;
* the median-width rule, including duplicate exclusion and the all-identical error;
* agreement with scikit-learn's `rbf_kernel` and `kneighbors_graph` on tie-free random data;
* the shared contract (symmetry, nonnegativity, [0, 1] range, zero diagonal, read-only,
  ID order, JSON-safe metadata) for every configuration, and input immutability;
* duplicates, ties with row-order invariance, disconnected components, isolated vertices,
  underflow, both `error` policies;
* invalid widths, neighbour counts, kinds, policies, unknown keys, nonfinite and
  overflowing coordinates, fewer than two samples;
* repeated builds, config round trips, the project config file, and label rejection.

## Limitations

* Dense n x n matrices: intended for the small instances QAOA can handle, not a
  scalable sparse-graph API.
* No epsilon-neighbourhood graph, adaptive/local widths (e.g. self-tuning per-point
  sigma), or other distances; they were not among the reviewed candidates.
* In the notebook's moons example, k = 3 still links the two moons through one
  bridge. Choosing k and sigma well for WDBC remains an experiment, not a claim here.
