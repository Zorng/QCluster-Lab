# QAOA circuit, objective callback, and measured-assignment decoding

This is the implementation for [Issue #16](https://github.com/Zorng/QCluster-Lab/issues/16).
It builds the standard QAOA circuit for the Ising cost from
[graph_objective.md](graph_objective.md) (Issue #15), exposes the objective callback that
the Issue #23 adapters in [optimizer_protocol.md](optimizer_protocol.md) expect, and makes
the measurement and selection policy from the literature review explicit
(`reports/quantum_computing/02_literature_review/03_clustering_and_qaoa/`).
The code is `src/quantum_clustering/qaoa.py`; the checks are `tests/test_qaoa.py`;
the walkthrough is [09_qaoa_circuit.ipynb](../notebooks/09_qaoa_circuit.ipynb).

Everything here runs on ideal PennyLane simulators. No noise model, hardware
compilation, or tuned `p`, `λ`, or shot count is chosen.

## Circuit

For `p` layers and shared parameters `θ = (γ_0, β_0, γ_1, β_1, …, γ_{p−1}, β_{p−1})`:

```
|ψ(θ)> = U_B(β_{p−1}) U_C(γ_{p−1}) … U_B(β_0) U_C(γ_0) |+>^n
U_C(γ) = exp(−i γ H_C)        U_B(β) = exp(−i β Σ_i X_i)
```

Every term of `H_C` is diagonal and they commute, so `U_C` is exactly a product of
standard rotations. The constant is a global phase and is dropped from the circuit only.

| Term of `H_C` | PennyLane gate | Angle | Gate definition |
|---|---|---|---|
| `J_ij Z_i Z_j` | `IsingZZ` on `(i, j)` | `2 γ J_ij` | `exp(−i t Z⊗Z / 2)` |
| `h_i Z_i` (zero for this cost) | `RZ` on `i` | `2 γ h_i` | `exp(−i t Z / 2)` |
| mixer | `RX` on every wire | `2 β` | `exp(−i t X / 2)` |

Pairs with `J_ij = 0` (`w_ij = λ`) get no gate. When `λ > 0` almost every pair has a
term, so a layer has up to `n(n−1)/2` two-qubit gates even for a sparse graph.
`QAOACircuit.parameter_map` gives every gate angle as a linear function of `θ`
(`gate_angles = parameter_map @ θ`), and `resources()` reports logical counts: qubits,
layers, gates per layer, and the total of two-qubit gates. Compiled depth and gate
counts depend on the backend and are not claimed.

The sign follows the literature review: `exp(−iγH_C)` paired with **minimizing**
`<H_C>`. Farhi et al. state QAOA for maximization. Here the same exponential is used
with minimization of the similarity-cut cost.

## Conventions

| Item | Convention |
|---|---|
| Parameter order | `gamma_0, beta_0, gamma_1, beta_1, …` (`parameter_names(p)`), declared in the `ObjectiveSpec`. |
| Wire order | Wire `i` is vertex `i` and `sample_ids[i]`. |
| Bit order | PennyLane's probability index `k` lists wire 0 as the most significant bit, which matches Issue #15's display order: `format(k, f"0{n}b")` is the assignment string. A test fails if this changes. A backend with another order must convert in its adapter. |
| Objective value | `<ψ|H_C|ψ>` **with** the constant = expected original cost `E[C(x)]`. Minimized. |
| Estimator | `shots=0`: exact expectation from the output distribution (an ideal reference). `shots>0`: mean cost of `shots` sampled outcomes. |
| Sampling | Outcomes are drawn from the device's output probabilities with a seeded NumPy generator. On a statevector device this is ideal finite-shot sampling. |
| Size | Statevector simulation is limited to 20 qubits (Issue #15's `EXACT_MAX_VERTICES`). Each sample is one qubit. |

## Objective callback for optimizers

`QAOAObjective(graph, penalty, p=…, shots=…, seed=…, device=None)` is an Issue #10
`ObjectiveCallback`: `θ → ObjectiveEvaluation(raw_value, loss, resources)`.

- Each call reports `ResourceUsage(objective_evaluations=1, circuit_executions=1, shots=shots)`.
  All `H_C` terms are diagonal, so one computational-basis measurement circuit gives
  every term.
- `problem()` returns an Issue #23 `OptimizationProblem` with that per-call bound and a
  gate-wise parameter-shift gradient (`pauli_rotation_gradient`). It maps each `IsingZZ`,
  `RZ` and `RX` gate to the declared `RZZ`/`RZ`/`RX` shift recipe. A full gradient costs
  `2 × (gates in the circuit)` evaluations, not 2 per shared parameter. A test compares
  it with finite differences of the exact expectation.
- `exact_expectation(θ)` and `probabilities(θ)` are **uncharged** simulator references for
  checks and plots. They are not free values inside a sampled comparison.
- The sampling generator is stateful. Create a fresh objective for each independent run.
- `device` accepts any PennyLane device that returns `qml.probs`, for example a noisy
  mixed-state device for later noise evaluation. Neither the cost definition nor the
  optimizer is built into the circuit.

## Measurement and selection policy

`decode_counts(counts, graph, penalty)` turns measured strings into one answer. Labels
are never used.

1. A string and its complement are the **same partition** (`0011` = `1100`). Their
   counts are merged under the lexicographically smaller string.
2. Each partition's cost is recomputed from the original definition (`original_cost`),
   not taken from the circuit.
3. **Selection:** the lowest-cost sampled partition with two nonempty groups.
4. **Ties** (Issue #15's relative `TIE_TOLERANCE`): higher merged count, then the
   smaller string. Every tied partition is recorded.
5. **No two-group string sampled:** the result is reported as completed but **invalid**
   (`valid=False`, reason `no_two_group_assignment_sampled`), carrying the sampled
   single-group assignment and its cost. A split is never invented.

`Decoding` keeps separate: `sampled_mean_cost` (estimates the expectation),
`selected.cost` (one assignment's cost), `most_frequent` (shown only for contrast: the
most frequent string need not have the lowest cost), shot count, valid-shot count, and
the number of distinct partitions. `solver_result(sample_ids)` returns the shared
`SolverResult`, with `objective_value` set to the selected assignment's cost.

## End-to-end run

`run_qaoa(graph, QAOAConfig(p, penalty, optimization_shots, final_shots, seed), …)` takes
either fixed `parameters` or an Issue #23 `OptimizerConfig` with `budget` and
`initial_parameters`, then:

1. trains (if an optimizer is given) with `optimization_shots` per evaluation;
2. draws `final_shots` **fresh** samples at the returned parameters, with a generator
   separate from training (`QAOAConfig.seeds()` derives both from the root seed);
3. decodes them with the policy above.

`QAOARun` records the configuration and seeds, the circuit description and resources,
the full `OptimizerRun`, the decoding, the **final-sampling resources separately from the
training resources**, the uncharged ideal expected cost at the returned parameters, and
the `SolverResult`. `to_dict()` is strict JSON for run records. If the optimizer returns
no parameters, the solver result is `failed` with the optimizer's reason.
`QAOASolver(...)` wraps this as an Issue #10 `Solver` (`graph → SolverResult`).

## Run records

`run_qaoa_experiment(features, dataset=…, config=QAOAConfig(…), graph_config=…, …)` runs the
whole QAOA path through Issue #11's runner and saves one v1 run record, like
`run_kmeans_experiment` and `run_spectral_experiment`. It takes either fixed `parameters` or
an `optimizer`, `budget` and `initial_parameters`, plus optional `scaling`, `pca_components`,
and `evaluation_space` / `evaluation_labels` for Silhouette and ARI after clustering.

| Stage (timed separately) | Resource phase | What it records |
|---|---|---|
| `preprocessing` | training | Optional scaling/PCA fitted on the selected unlabeled rows |
| `graph` | training | The similarity graph and its diagnostics |
| `qaoa_training` | training | The optimizer's complete totals (`record_optimizer`), or measured zero for fixed parameters |
| `final_sampling` | final | One circuit and `final_shots` shots |

The record keeps:

- `configuration`: method `qaoa_similarity_cut`, the `QAOAConfig` with derived seeds, the
  graph settings, the objective configuration, the parameter mode (fixed or optimized, with
  the vectors), the optimizer settings, the budget (enforced by the runner) and the execution
  mode (`simulation`, `hardware: false`, backend, qubits);
- `seeds`: the root seed, the training and final sampling seeds, and the optimizer seed;
- `outputs.qaoa`: the circuit description and resources, the full optimizer run, the returned
  parameters, the decoding (selected partition, ties, most frequent string, sampled mean cost,
  shot counts) and the uncharged ideal expected cost;
- `outputs.solver`: the shared `SolverResult`, whose `objective_value` is the selected
  assignment's cost.

Inputs that cannot run are rejected **before** execution, with nothing saved: more than 20
samples (one qubit each), a wrong parameter source or length, or labels without an
evaluation space. Failures during execution are saved as failed records. An optimizer that
ends with `status="failed"` makes the run `failed` with reason `optimizer_failed: …`: no final
sampling happens, and its last iterate is kept in `outputs.qaoa.optimizer_run`, not used as an
answer. A run where no two-group string is sampled is `completed` but invalid.

## What the checks cover

| Check | Test |
|---|---|
| Circuit = `Π expm(−iβΣX) expm(−iγH_C)` on `|+>^n`, built from full matrices with vertex 0 as the leftmost factor, for p = 1, 2, 3, on an asymmetric Hamiltonian with single-Z fields | `test_matches_direct_matrix_calculation` |
| The callback's own circuit matches that reference on a graph with no mirror symmetry | `test_objective_distribution_matches_reference` |
| `exp(−iγH)`, not `exp(+iγH)` | `test_cost_sign_convention` |
| Vertex 0 is the leftmost displayed bit | `test_bit_order_vertex_zero_is_leftmost` |
| `<H_C>` = `Σ_x P(x) C(x)` with `C` from the definition | `test_expectation_equals_direct_cost_average` |
| Gate-angle map and omitted zero-coefficient gates | `test_parameter_order_and_gate_map` |
| Parameter-shift gradient = finite differences | `test_parameter_shift_gradient_matches_finite_difference` |
| COBYLA, SPSA and Adam reduce the expected cost, with exact resource counts | `test_optimizers_reduce_expected_cost_and_account` |
| Seeded, unbiased shot estimates | `test_shot_estimates_are_seeded_and_unbiased` |
| Selection, label-swap merging, ties, invalid results, malformed counts | `DecodingTests` |
| Reproducible runs, separate seeds, final samples independent of training draws, optimized run reaches the exact optimum on a fixture | `RunTests` |
| Saved v1 records: stages, training/final resources, seeds, selected cost, fixed vs optimized, failed optimizer, rejection before execution, evaluation after clustering | `ExperimentRecordTests` |

I checked that the tests catch deliberate bugs: a flipped cost sign, a mixer angle of
`β` instead of `2β`, reversed bit order, and a reversed tie rule each make tests fail. For
the run records: final usage charged to training, optimizer totals not recorded, sampling
after a failed optimizer, a missing qubit limit, and final sampling reusing the training
generator each make tests fail.

## Limitations

- Ideal simulation only. Noise, mitigation and hardware compilation are later tasks;
  the `device` argument is where a noisy device plugs in.
- One qubit per sample, at most 20 here. Reducing features with PCA does not reduce qubits.
- `p`, `λ`, the shot counts and the optimizer settings are untuned. The fixtures show
  correctness, not clustering quality on WDBC.
- A finite-depth run with a practical parameter search does not guarantee the optimum.
  The selected assignment's cost should be compared with `exact_solve` on small instances.
