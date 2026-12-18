# Full-feature measured PCA subspaces

This study extends the two-feature demonstration without changing its API. It fits z-score scaling to the same 569 WDBC observations and 30 features for both methods, then compares two- and four-dimensional subspaces. Labels are excluded. The five-qubit target is padded from 30 to 32 basis states; the 12-qubit phase register brings the simulated total to 17 qubits.

The covariance and its normalized unitary are built classically. The structured ideal QPE simulator propagates every target basis state of a maximally mixed target and applies the inverse Fourier transform by FFT. It does not derive the selection or output from the classical covariance eigensystem. Its complex joint amplitudes are checked against independently assembled small Qiskit circuits. Discovery measurements select separated phase peaks from counts alone; selection uses a mass threshold proportional to the expected one-state weight and a minimum bin separation. Merged or unresolved boundaries are rejected, although finite-shot peaks and leakage cannot guarantee perfect resolution.

For each of 243 tensor-product Pauli settings, fresh measurements are drawn and conditioned on the selected phase windows. Linear inversion estimates the postselected density matrix; projection to a positive trace-one matrix, real projection, padding removal and orthonormalization yield the measured subspace. The implementation records the correction, imaginary norm, retained mass, boundary gap and padding leakage and uses fixed engineering tolerances; these are not statistical confidence guarantees. Scores use the resulting subspace, whose basis is not necessarily ordered by individual eigenvalue. The classical eigensystem is used only for the independent comparison.

`configs/full_feature_pca.json` fixes 12 phase bits, 1,048,576 discovery shots and 8,192 shots per tomography basis, with seeds 7, 42 and 101. Each successful fit uses 243 tomography settings plus discovery; shots rejected by postselection are counted. The mixture probabilities are evaluated exactly in the structured simulator and then sampled: these are simulated measurement settings, not Qiskit hardware executions. The QPE operator-array byte count is not peak process memory; memory is otherwise unmeasured. Wall-clock timing is simulator time. Classical data preparation, operator construction, postselection, reconstruction, and score projection must not be omitted from efficiency claims.

## Run or replay the notebook

Open [Notebook 20](../notebooks/20_full_feature_pca_comparison.ipynb) from the repository root or `notebooks/` with the project kernel. Preview and fresh execution use the local `data/raw/wdbc.data` file. The notebook keeps all 30 original features by default. To try a named panel, use these settings in the configuration cell.

```python
feature_names = ["mean_radius", "mean_texture", "mean_smoothness", "mean_symmetry"]
retained_components = [2]
mode = "preview"
```

Both PCA branches fit the same selected columns and the same 569 rows. The measured fitter requires at least two effective features after scaling and a retained count smaller than the effective feature count. For example, two input features allow one retained component. Captured variance is relative to the total variance of the selected panel, so percentages from different panels refer to different totals.

- **Preview** shows the covariance and padded shapes, feature and phase qubits, and planned measurement work. These are estimates for the configured panel before sampling.
- **Fresh** runs the configured comparison and writes a new `results/selected_feature_pca/study-*/comparison.json` with fit results, measured resources, failures, and provenance. This is the notebook’s fresh output location even when all 30 features are used.
- **Saved** reads the `comparison.json` file set in `saved_result`. The default path is the historical `results/full_feature_pca/comparison.json`. Replay uses the recorded settings and results and requires no new simulation or raw WDBC file.

The protocol measures representation agreement in ideal simulation. It provides no evidence of hardware performance or quantum speedup.
