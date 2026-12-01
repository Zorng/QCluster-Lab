# QAOA finite-shot and noise experiment

Issue #49 compares the same frozen QAOA circuit under ideal sampling, synthetic gate noise, and screenshot-based readout noise. The exact ideal expectation is the reference. Repeated shot batches show sampling variability around each condition's own exact expectation.

## Fixed inputs

[The experiment configuration](../configs/noise_experiments.json) declares the four-point synthetic fixture, noise rates, three measurement root seeds, and 1,024 final shots per seed and condition. Each repeat uses the same seed across conditions to pair the comparisons. The QAOA runner derives and records the final sampling seed separately. The dataset, sample order, representation, graph, objective, penalty, depth, angles, and decoder are fixed within each comparison.

Run the fixture first and inspect its final-sampling wall time. The optional WDBC comparison uses the eight-sample #48 evaluation subset with subset seed 4801, ideal finite-shot condition, repeat 1, and COBYLA. This source is declared before the run. Use its returned angles and original preprocessing and graph settings. Verify the raw data checksum, ordered sample IDs, input identity, and reconstructed edge weights before running. Diagnoses play no role in this experiment.

Gate-noise simulation is limited to eight wires. A dense complex128 density matrix alone uses about 1 MiB at eight wires and grows by a factor of four per extra wire. The simulator also allocates intermediate arrays.

## Noise models

| Condition | Simulator and measurement model |
|---|---|
| Ideal | PennyLane `default.qubit` provides the statevector probabilities. Seeded NumPy draws provide the finite-shot estimate. |
| Gate only | PennyLane `default.mixed` propagates the density matrix with independent one-wire Pauli depolarization. The synthetic rates are 0.002 after each one-qubit gate and 0.01 on each participating wire after each two-qubit gate. The rate is the total probability of applying X, Y, or Z, split equally. [PennyLane channel definition](https://docs.pennylane.ai/en/stable/code/api/pennylane.DepolarizingChannel.html) |
| Readout only | PennyLane `default.qubit` provides ideal probabilities. Each wire has two conditional misassignment probabilities, which transform the distribution before sampling. |

The gate-noise path uses the executed basis `Hadamard`, `RX`, `RZ`, and `CNOT`. It explicitly expands each logical `IsingZZ(angle)` into `CNOT`, target `RZ(angle)`, and `CNOT`. A channel follows each executed one-qubit operation, including initial Hadamards and decomposition RZs. Two independent channels follow each CNOT, one per wire. There is no hardware routing or compilation. A tape-level test checks the operation sequence after PennyLane preprocessing for both ordinary and shifted angles. Zero configured rates agree with ideal probabilities within absolute tolerance `1e-10`.

The readout values come from the two **Prob meas0 prep1** and **Prob meas1 prep0** columns in the teacher-provided IBM calibration screenshot for `ibm_boston`. The screenshot shows a relative update time and gives no exact calibration timestamp. The configuration transcribes rows 0–7 at the displayed precision. Logical wire `i` takes probabilities from screenshot row `i`, with the first four rows used by the fixture. This pairing uses IBM's assignment-error definitions with independent errors across wires. The experiment makes no hardware performance claim. The T1/T2, initialization, and gate-error columns are outside this model. [IBM calibration field definitions](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/qpu-information)

## Records and interpretation

- **Exact probability expectation** is the cost averaged over the simulator distribution, after any configured gate or readout effects. Its shift from the exact ideal reference measures the effect of the chosen noise model at the frozen angles.
- **Sampled mean cost** is the average cost in the 1,024 drawn outcomes. Its difference from its own condition's exact expectation is sampling error for that repeat. The cost of the selected two-group partition is a separate quantity.
- The same probability evaluation serves both the exact expectation and sampling. A successful attempt records one final simulator circuit execution and 1,024 generated outcomes, with zero training work and zero additional diagnostic work. Stage timing for final sampling includes probability evaluation, readout if enabled, draws, decoding, and expectation calculation. The pipeline timer also includes preprocessing, graph construction, and QAOA setup. Source selection and export time are outside that boundary.
- The saved v1 records carry backend and versions, noise placement and parameters, measurement and subset seeds, frozen angles, parameter-source run ID where applicable, and Git commit and source digest. Each CSV row points to one saved attempt and retains failed and invalid outcomes and their reasons.

Open [Notebook 17](../notebooks/17_noise_experiments.ipynb) from the repository root or `notebooks/`. The fixture runs with the notebook dependencies and works offline. To also replay WDBC, set `QCLUSTER_NOISE_SOURCE_DIR` to a Notebook 16 evaluation directory containing `attempts.csv` and `runs/`, and place the matching dataset at the configured local path. The notebook writes the config snapshot, records, CSV, and plots under the ignored `results/noise_experiments/` directory.

These experiments freeze the angles. Noisy optimization and frozen-parameter ZNE are separate follow-up studies.
