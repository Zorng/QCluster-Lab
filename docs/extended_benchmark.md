# Extended WDBC benchmark

The grid uses two scaling options, three representations, three subset sizes, three subset seeds, and five methods. It gives **270 no-noise runs**, plus **162 frozen-angle replays** at eight samples, for **432 runs**. The report table gives each run its own row and lists Silhouette, ARI, and timing in separate columns.

- Scaling is z-score or centered range. Both use all 569 unlabeled rows for fitting. The two-component classical and quantum-assisted PCA fits use the same scaled data. No PCA uses the scaled 30 features. The QPCA measurement seed is fixed at 42 so all methods using that representation see the same features.
- The subset seeds are 7, 42, and 101 for sizes 8, 12, and 16. Each matched comparison uses the same ordered sample IDs. K-Means and the label-assignment step in spectral clustering use seed 42 and ten starts. QAOA's optimizer and sampling seeds are derived from the subset seed and the first seed pair in `optimizer_comparison.json`.
- Spectral and QAOA build a full RBF graph with the median pairwise distance as bandwidth on each prepared subset. QAOA uses the optimizer study's depth-one circuit, balance penalty 1, shared starting angles, 400-evaluation cap, 256 shots per training evaluation, and 1,024 fresh final shots. Several complete Adam updates may fit at eight samples, while a dense 16-qubit circuit admits only one under this budget.
- The three noisy conditions replay the corresponding ideal run's trained angles using the same final sampling seed. Depolarization runs on PennyLane `default.mixed`, and its configured readout errors act on the resulting probabilities before sampling. The benchmark uses `lightning.qubit` for ideal and readout-only statevector runs. The smaller gate-noise limit keeps those runs at eight qubits. Hardware runtimes require a separate measurement.
- All Silhouette values use the shared z-scored original feature space. ARI compares the discovered groups with diagnoses after clustering. The report's time to partition covers preprocessing through clustering for the no-noise runs. Its final QAOA sampling and decoding column uses the same timing boundary for the ideal, depolarizing, readout, and combined conditions. Each no-noise time to partition includes the measured shared fit once for that row. The study wall time charges shared fits only once per representation.
- The detailed CSV records selected-split and exact-optimum hits. The exact optimum enumerates valid splits on the same graph, accounting for swapped labels. A uniform random sample of 1,024 bitstrings from that graph uses the same decoder to provide a classical sampling diagnostic. Its expected chance of hitting an optimal split and its observed optimal hit count both appear in the CSV. This diagnostic shares one result across the three QAOA optimizers for that case and adds no simulator runs to the grid.

## Run and inspect

Open [Notebook 23](../notebooks/23_extended_benchmark.ipynb) with the project Python kernel. **Run All** starts in `preview` mode and displays the planned case and attempt counts. The full configured grid plans 432 attempts. Preview does not run the solvers.

- Set `mode = "fresh"` to execute the experiment. Leave `pilot = False` for the full grid or set `pilot = True` for the two preset pilot cases. Each execution writes to a new study folder under `results/extended_benchmark/`.
- Set `mode = "saved"` and `saved_study` to a completed study directory to read its recorded `study.json` and `runs.csv`. Any pilot setting shown with the replay comes from that saved study.

The same runner is available from the QCluster-Lab root. `--data` supplies the WDBC file path. The runner verifies its checksum and requires the selected PennyLane device to be installed. Use the project Python environment. The first command below runs the pilot. The second runs the full grid.

```powershell
$env:OMP_NUM_THREADS = '1'
python -m quantum_clustering.extended_benchmark --data data/raw/wdbc.data --pilot
python -m quantum_clustering.extended_benchmark --data data/raw/wdbc.data
```

`--pilot` runs range + QPCA at eight samples and z-score + no PCA at 16 samples, both on seed 7. The study directory under `results/extended_benchmark/` holds `benchmark_table.md`, `runs.csv`, the underlying version-one records, and `study.json`. The manifest records configuration, fitted representation diagnostics, software versions, source provenance, and completion counts. The CSV is written as attempts complete, and failed or invalid attempts retain their reasons.
