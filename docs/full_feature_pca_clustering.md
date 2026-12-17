# Full-feature PCA downstream clustering

Issue #61 compares how two- and four-dimensional PCA representations affect K-Means, spectral clustering, and QAOA. The full-feature PCA code entered `main` in PR #64 (`fa1aaca`). [Notebook 20](../notebooks/20_full_feature_pca_comparison.ipynb) compares the subspaces themselves. [Notebook 18](../notebooks/18_pca_clustering_comparison.ipynb) covers the earlier two-feature study.

## Matched experimental protocol

The [configuration](../configs/full_feature_pca_clustering.json) pins the WDBC checksum. One z-score fit uses all 569 unlabeled observations and all 30 features in source order. For each retained dimension, the study fits classical PCA once and fits the measured PCA subspace with seeds 7, 42, and 101. The scores are linked to their fit IDs and keep the full ordered sample population. A failed or unresolved fit has no scores and its planned solver attempts are recorded as skipped.

Subset seeds 4801, 4802, and 4803 each pick eight samples without using diagnoses. Select the IDs once and extract those rows from every verified representation. For each subset, a full RBF graph uses the median pair distance of the scaled original features as a common bandwidth. Spectral clustering and QAOA rebuild their weights from their own input coordinates. QAOA operates on eight wires. The matched settings use two clusters, the configured K-Means++ settings, and depth-one QAOA with balance penalty 1, a fixed initial point, exact-expectation COBYLA training capped at 80 evaluations, and 1,024 ideal final shots.

The two solver repeats pair the solver and QAOA sampling seeds across the representations. Each quantum fit is crossed with every subset and downstream repeat. This separates changes in PCA readout from downstream changes across repeats. The two repeat settings vary the solver and final sampling seeds together, so they describe joint downstream variability. One classical run per dimension, subset, repeat, and solver is reused in the pairing table across quantum fit seeds. The pairs share those baselines and support descriptive comparisons.

For every successful fit and subset, a seeded orthonormal change of basis checks squared distances and RBF weights within `1e-10`. Differences between fitted subspaces can change distances, even though orientation inside a fixed subspace preserves them. The unit checks include a controlled partition comparison across bases.

## Evaluation and cost boundaries

Silhouette uses the same scaled original 30-feature coordinates. Diagnoses are used only for external ARI. Pair deltas are quantum-assisted PCA minus classical PCA. Partition agreement is a separate ARI computed between the two solver outputs. Costs retain their own units. K-Means records squared-distance inertia. Spectral clustering and QAOA record the edge weight cut by each valid partition. QAOA also records its penalized assignment cost through the solver contract.

The summary reports planned and available pairs, missing outcomes, median differences, and observed ranges. Solver runtime covers the existing pipeline from prepared subset coordinates to the returned partition. It includes graph construction where applicable. Metric time, shared scaling, bandwidth selection, PCA fitting and quantum readout are separate. The study charges the scaler once and each PCA fit once. All downstream records link to the prepared fit with zero PCA cost charged inside the solver run. Discovery and tomography shots include rejected measurements. The full-feature QPE and tomography run in simulation, and the reported times describe that environment. Retained variance by itself establishes neither clustering quality nor execution advantage.

## Running and reading the results

Open [Notebook 22](../notebooks/22_full_feature_pca_clustering.ipynb) from the repository root or `notebooks/` with the project kernel. Preview and fresh execution use the matching dataset at `data/raw/wdbc.data`.

- **Preview** is the default. It shows the selected features, retained components, and planned quantum PCA work. The QAOA qubit count follows the subset size.
- **Fresh** runs the configured experiment. With `feature_names = None` and `retained_components = [2, 4]`, output goes to `results/full_feature_pca_clustering/study-*/`. An explicit list of feature names writes to `results/selected_feature_pca_clustering/study-*/`. Both representations use the same selected columns and the same matched subsets. Silhouette still uses the full scaled original 30-feature space.
- **Saved** reads the `study.json` file set in `saved_study` and its exported tables and figure. Keep those files together. Replay requires no new experiment or raw WDBC file.

The config snapshot, data hash, Git information, and dependency versions identify the inputs of a fresh study.

`study.json` is the versioned entry point for saved-result readers. It lists the relative paths to the exported tables, fit records, and per-attempt v1 solver records. The `attempts.csv` includes skipped rows with null solver run IDs and reasons. `pairs.csv` links the classical and quantum attempts and `paired_summary.csv` gives the descriptive comparison. `fit_resources.csv` covers fit timing and measurement work, `rotation_checks.csv` records the geometry checks, and `paired_quality.png` is the report figure. The notebook writes that figure before publishing the completed manifest. Paths in the manifest are relative to the study directory, so the folder can be shared independently of the local workspace. Generated artifacts are Git-ignored.
