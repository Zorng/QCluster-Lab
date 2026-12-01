# End-to-end comparison of K-Means, spectral clustering and QAOA

This is the design for [Issue #40](https://github.com/Zorng/QCluster-Lab/issues/40). It runs
all three clustering methods on the same WDBC subsets through the existing experiment
wrappers and saves every attempt as a v1 run record. The code is
`src/quantum_clustering/comparison.py`; the settings are
[configs/end_to_end_comparison.json](../configs/end_to_end_comparison.json); the checks are
`tests/test_comparison.py`; the walkthrough is
[15_end_to_end_comparison.ipynb](../notebooks/15_end_to_end_comparison.ipynb).

It adds no algorithm, metric or record format. It lines up
`run_kmeans_experiment` (#21), `run_spectral_experiment` (#14), `run_qaoa_experiment` (#37)
and the shared evaluation (#22) so that the only thing that differs between attempts on a
subset is the method.

## Matched conditions

| Held fixed per subset | How |
|---|---|
| Samples and their order | One `select_subset(features, n, seed)` call per seed, shared by all methods. It reads no labels. |
| Representation | Each wrapper fits the same z-score scaling and 2-component PCA on the selected unlabeled rows. |
| Graph (spectral, QAOA) | The same full RBF graph with σ = median pairwise distance, built from those PCA scores. |
| Evaluation space | z-scored original features, fitted once on all 569 unlabeled rows (`prepare_evaluation_space`) and used to score every subset. |
| References | Diagnoses go only to `evaluation_labels`; the runner aligns them by ID after clustering, for ARI. |

The record's `dataset.selection` stores the subset method, size and seed with
`labels_used: false`. `dataset.comparison` names the comparison, and
`configuration.representation.input_metadata` repeats the comparison name and subset seed.

## Settings

All settings are in the configuration file and are checked by `settings_from_config` before
any run starts. The checks cover the config version, distinct known methods, subset size,
QAOA's 20-sample limit (only when QAOA is selected), distinct seeds, the evaluation fit
population, and one γ and one β per layer. `run_comparison` also refuses a dataset whose
checksum differs from the configured one.

| Setting | Value | Status |
|---|---|---|
| Subsets | 12 samples, seeds 0–7 | Small because QAOA needs one qubit per sample |
| Representation | z-score, PCA with 2 components | Shared by all methods |
| Graph | full RBF, median σ | Untuned |
| K-Means | k-means++, 10 starts, seed 42 | Same as the #21 baseline; also used inside spectral |
| QAOA | p = 2, λ = 1.0, exact training expectations, 2048 final shots | Untuned |
| Optimizer | COBYLA, 100 evaluations, start 0.2 for every angle | Untuned |

No setting was chosen by looking at diagnoses or metric values.

## Outputs

`run_comparison` returns every record, including invalid and failed ones (none occurred in
the run below). `comparison_rows` flattens them into one row per attempt: method, subset seed,
run ID, status, validity and reason, cluster sizes, Silhouette and ARI with their reasons,
time, resources and the method's own assignment cost. For QAOA it adds the gap to the exact
optimum: `qaoa_objective_gap` runs `exact_solve` on the graph saved in the record, with the
same λ. `method_summary` gives per-method counts and medians, with the number of values behind
each median. Every method saw the same subsets, so medians compare matched conditions, and
missing values are skipped rather than counted as zero.

## Result of the configured run

Recorded on 2026-12-01 with the configuration above. The run is deterministic given the same
data, code and library versions.

| Method | Valid runs | Median Silhouette (n) | Median ARI (n) | Median seconds | Circuits / shots |
|---|---|---|---|---|---|
| K-Means | 8 of 8 | 0.333 (8) | 0.594 (8) | 0.005 | 0 / 0 |
| Spectral | 8 of 8 | 0.292 (8) | 0.653 (8) | 0.007 | 0 / 0 |
| QAOA (p = 2) | 8 of 8 | 0.295 (8) | 0.516 (8) | 2.29 | 808 / 16 384 |

- **QAOA reached the exact optimum of its objective on all 8 subsets.** So its differences
  from the other methods come from the objective (similarity cut plus the λ = 1 balance
  penalty), not from the quantum search.
- The three methods returned the identical partition on 4 of the 8 subsets (seeds 1–4). Where
  they differ, the balance penalty tends to give QAOA more even groups.
- QAOA's time is classical simulation of a 12-qubit circuit: about 400 times slower than
  K-Means here.

## Limits

- 8 subsets of 12 samples: the differences are descriptive, not statistically tested.
- Ideal simulation only; no noise, hardware or compilation.
- λ, p, the graph and the optimizer budget are untuned. This shows that the pipeline works
  and that QAOA solves its objective on small instances. It does **not** show that QAOA
  clusters WDBC better, and it is not evidence of quantum advantage.
- Next: choose λ and the graph without labels (for example on separate development subsets),
  add noise models, and use more subsets.
