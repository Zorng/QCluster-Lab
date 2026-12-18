# Frozen-parameter QAOA zero-noise extrapolation

Issue #60 tests whether ZNE improves the estimated expected similarity-cut cost under the synthetic gate-noise model from [Issue #49's protocol](noise_protocol.md). Run the four-qubit fixture first and then optionally replay the eight-sample WDBC subset from Issue #48. Both comparisons use frozen angles. Readout noise is disabled. The cost includes the original objective's balance penalty and Ising constant.

## Inputs and feasibility

The [study configuration](../configs/zne_experiments.json) sets the seeds, shot budget, and limits. The existing [noise configuration](../configs/noise_experiments.json) supplies the fixture, synthetic rates, and WDBC source selector. The fixture uses \((\gamma,\beta)=(0.3,0.4)\), depth 1, and penalty 1. The optional WDBC replay requires the #48 evaluation directory that contains `attempts.csv` and `runs/`. It selects COBYLA, subset seed 4801, repeat 1, and the ideal finite-shot condition. The replay checks the dataset checksum, ordered sample IDs, feature digest, and reconstructed graph weights before using the saved angles. The replay uses the source's classical preprocessing. Reference diagnoses play no part.

The simulator supports up to eight noisy wires. The pilot first checks the requested scale-5 gate count against the configured cap of 600. It then evaluates each required circuit once, in order. The 30-second setup budget is checked between executions and stops subsequent stages if exceeded. It cannot interrupt an already submitted simulator call. Pilot distributions are used for the shot batches, so their circuit counts and times appear once in the diagnostic. WDBC source or feasibility failures are saved with the reason.

## Folding and extrapolation

After each logical `IsingZZ` is decomposed into `CNOT → RZ → CNOT`, uniform local folding replaces each executed gate `G` with `G(G†G)^k` for `k = 0, 1, 2`. This gives executed-gate count multipliers 1, 3, and 5. The realized noise response is determined by the circuit and the synthetic model. Hadamard and CNOT are self-inverse. RX and RZ use the negated angle for their inverses. The simulator applies one-wire Pauli depolarization after every executed gate on each participating wire, including state preparation and inverse operations. The rates are 0.002 for a one-qubit gate and 0.01 per wire for a CNOT. Gate placement and counts are checked on the tape returned by PennyLane preprocessing before execution. The fixture also compares the full noiseless matrices with the logical circuit up to global phase, using a maximum entrywise tolerance of `1e-10`. [Digital zero-noise extrapolation](https://arxiv.org/abs/2005.10921)

Estimate the cost at each scale from the mean of its sampled bitstring costs. The predefined fit is an equally weighted least-squares line through scales 1, 3, and 5. Its intercept at zero is

$$\widehat E_{\rm ZNE}=\frac{13}{12}\widehat E_1 + \frac{1}{3}\widehat E_3 - \frac{5}{12}\widehat E_5.$$

Every ZNE estimate uses all three scales and remains unclipped. The exact noiseless expectation is used for scoring only. The experiment evaluates the cost expectation under synthetic simulator noise. It does not evaluate clustering quality, quantum hardware performance, or error correction. [Mitiq linear extrapolation options](https://mitiq.readthedocs.io/en/stable/guide/zne-3-options.html)

## Shot budgets and reporting

| Method | Scale 1 | Scale 3 | Scale 5 | Total per seed |
|---|---:|---:|---:|---:|
| Unmitigated | 3,072 | — | — | 3,072 |
| ZNE | 1,024 | 1,024 | 1,024 | 3,072 |

The 30 configured seeds identify paired comparisons. Each seed produces independent NumPy sampling streams for the baseline and the three ZNE scales. The analytic reference and three noisy scale probabilities are evaluated by PennyLane once per instance. The reported shots are simulated draws from those probabilities. Gate folds increase circuit length even at equal shot budgets. Failed or skipped scales invalidate the corresponding ZNE estimate, and results and shots from discarded batches are retained.

Bias is the mean signed error against the exact ideal reference. Variance is sample variance across repeats in squared cost units. MAE and RMSE summarize absolute and squared errors in cost units. These statistics use matched complete seed pairs. The tables also give completion and shot totals so unavailable pairs are visible.

The companion JSON records use their own `frozen_qaoa_zne_diagnostic` v1 kind with `resources.diagnostic` counters compatible with the [run record convention](run_records.md). They link to the source run, retain the frozen parameters, and use a diagnostic timing boundary. They can be read independently of the partition records. Diagnostic time includes circuit construction, fixture equivalence checks, device preprocessing and execution, sampling, and summary calculations. The source input verification time is reported separately. Completed circuit executions and submissions are counted separately. Export and plotting time are outside both boundaries.

## Running the notebook

Open [Notebook 21](../notebooks/21_zne_experiments.ipynb) with the project kernel. With `saved_study = None` and no source set, **Run All** executes the four-qubit fixture and records the WDBC case as skipped.

- To also run the eight-sample WDBC diagnostic, set `QCLUSTER_ZNE_SOURCE_DIR` to the matching Notebook 16 evaluation directory before launching the kernel. The directory must contain `attempts.csv` and `runs/`. The notebook also needs the verified `data/raw/wdbc.data` file. WDBC runs only after the fixture completes successfully.
- To inspect an existing diagnostic, set `saved_study` to its `results/zne_experiments/study-*/` directory. The notebook reads the saved fixture and WDBC records and displays their results without rerunning the simulator or writing to that directory.

A fresh execution writes the protocol snapshots, one JSON record per instance, summary and batch CSVs, circuit-stage CSV, and diagnostic plots to a new `results/zne_experiments/study-*/` directory.

## Verification run

Both instances completed all 30 seed pairs with PennyLane 0.45.1. WDBC used the frozen angles from Notebook 16 source run `run-8a9d4145973f4621be69fc8f3cd2ce27`. The fixture and WDBC noisy circuits executed 26/78/130 and 100/300/500 gates, respectively, at scales 1/3/5. These counts exclude the noise channels, which are counted separately in `circuit_stages.csv`.

| Instance | Method | Signed bias | Sample variance | RMSE |
|---|---|---:|---:|---:|
| Four-qubit fixture | Unmitigated | -0.01597 | 0.0000600 | 0.01770 |
| Four-qubit fixture | ZNE | -0.00800 | 0.0003852 | 0.02089 |
| Eight-sample WDBC | Unmitigated | -0.01102 | 0.0006114 | 0.02669 |
| Eight-sample WDBC | ZNE | -0.00662 | 0.0028827 | 0.05320 |

In this run, the extrapolated mean was closer to the exact expectation for both instances. The estimates varied more across seeds, and RMSE increased for both instances at the fixed shot budget.
