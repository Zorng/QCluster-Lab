# QAOA optimizer adapter protocol

Issue #23 implements COBYLA, first-order SPSA, and Adam using Issue #10's
objective and result contracts. The [QAOA implementation](qaoa_circuit.md)
from Issue #16 uses all three adapters with the graph objective in ideal
simulation. Issue #37 adds `run_qaoa_experiment`, which saves optimizer
training and final sampling as separate resource phases in a v1 run record.

Start with [13_optimizer_checks.ipynb](../notebooks/13_optimizer_checks.ipynb)
for the adapter fixtures or [09_qaoa_circuit.ipynb](../notebooks/09_qaoa_circuit.ipynb)
for the integrated QAOA walkthrough. The core installation includes SciPy and
PennyLane.

## Selected methods and initial settings

Settings are declared in [optimizer_checks.json](../configs/optimizer_checks.json)
before the notebook runs. They are provisional development settings, not tuned
recommendations for the final graph instances. Run records include the installed
SciPy, NumPy, and PennyLane versions, Python version, adapter version,
configuration, initial vector, and seed per attempt.

| Method | Implementation | Initial development settings |
|---|---|---|
| COBYLA | `scipy.optimize.minimize(method="COBYLA")` | `rhobeg=0.5`, `tol=1e-6`, `max_evaluations=80`; unconstrained, no angle wrapping. |
| First-order SPSA | Explicit NumPy update | `a=0.1`, `c=0.1`, `A=5`, `alpha=0.602`, `gamma=0.101`, one perturbation pair, at most 30 updates. |
| Adam | `pennylane.AdamOptimizer` | Learning rate 0.05, beta1 0.9, beta2 0.999, epsilon 1e-8, at most 30 updates. |

```python
import numpy as np
from quantum_clustering.interfaces import OptimizationBudget
from quantum_clustering.optimizer_fixtures import quadratic_problem
from quantum_clustering.optimizers import OptimizerConfig, run_optimizer

run = run_optimizer(
    quadratic_problem(), np.array([1.5, -1.0]),
    config=OptimizerConfig("adam"), budget=OptimizationBudget(200, 0),
)
print(run.result.parameters, run.result.loss, run.result.resources)
```

For the exact shared Optimizer callable signature, construct
`OptimizerAdapter(config, evaluation_bound, gradient_factory=...)`; it returns
`OptimizerResult` and refuses to hide incomplete accounting. Use the detailed
`run_optimizer` API when saving configurations, traces, and partial-failure details.

COBYLA's `maxiter` option limits function evaluations, not a common iteration
budget. SciPy changed to PRIMA in 1.16; older compatible installations use a
different implementation, so preserve the version and do not pool their results.
SPSA uses independent Rademacher +/-1 perturbations and explicit decreasing gain
schedules. PennyLane's Adam applies bias correction through the step size and
adds epsilon to the square root of the uncorrected second moment. The adapter
passes the gradient it has already charged to `apply_grad`, so the update itself
requires no additional objective evaluations.

References: [SciPy COBYLA](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-cobyla.html),
[SPSA software/method support](https://docs.pennylane.ai/en/stable/code/api/pennylane.SPSAOptimizer.html),
[PennyLane Adam](https://docs.pennylane.ai/en/stable/code/api/pennylane.AdamOptimizer.html),
[Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980), and
[parameter-shift recipes](https://docs.pennylane.ai/en/stable/code/api/pennylane.gradients.param_shift.html).

## Callback and loss contract

An objective takes an ordered finite parameter vector and returns
`ObjectiveEvaluation(raw_value, loss, ResourceUsage(...))`. Adapters optimize the
declared minimization loss: raw value for minimization, negative raw value for
maximization. No hidden affine rescaling, bounds, clipping, or angle periods are
assumed. Initial vectors and objective direction are shared across methods.

A provider must also declare a conservative per-request `ResourceUsage` bound.
The optimizer checks the complete next unit of work against the remaining
objective/shot budget **before** starting it. Actual returned deltas, including
failed-request deltas, are charged once. Returning usage above a declared bound
is a provider violation: retain actual consumption, mark failure, and do not
claim that already executed work could be undone. Ordinary exceptions without
resource information are an accounting-contract failure, not known zero usage.
Unexpected malformed callback returns are likewise retained as failures.

## Adam gradient route and verification

Adam requires an explicit gradient-plan provider. No automatic simulator gradient
is selected silently. A plan lists the actual objective requests, conservative
request bounds, and linear postprocessing weights for the **declared shared
parameters**. The adapter reserves the entire gradient plus its monitoring call.
Plan builders only describe requests; they must not execute objectives or perform
uncharged calibration while constructing a plan.

The provided parameter-shift builder supports declared RX/RY/RZ/RZZ gates with
their standard Pauli-rotation convention, each gate angle an affine function of
the shared parameters. It shifts one gate occurrence at a time by +/-pi/2 and
applies the affine-map chain rule. Shared angles can therefore require many more
than two circuit requests per shared parameter. Unsupported gates require a
verified alternative plan; they must not use this recipe by assertion.

The three-qubit p=1 validation fixture uses a weighted path MaxCut cost, |+> initial
state, cost RZZ angles `-weight * gamma`, and RX angles `2 * beta`. It drops only
the cost unitary's global phase. Two cost gates and three mixer gates give five
dependent gate occurrences: a complete basic gate-wise gradient uses ten circuit
requests, despite having only two shared parameters. Tests compare the shift
gradient with central differences of an exact-statevector reference at multiple
points. Both exact and finite-shot fixture calls report their logical simulation
counts.

The integrated `QAOAObjective.problem()` supplies a gate-wise parameter-shift
plan for the circuit's shared angles. The [QAOA tests](../tests/test_qaoa.py)
compare it with finite differences of the exact expectation and verify the
optimizers' resource counts. These exact reference calculations are test
diagnostics. Sampled runs charge every shifted evaluation and its shots.
Noise models and hardware compilation need separate validation and accounting.

A central-difference plan is also available for deterministic synthetic checks.
It records its 2d objective estimates and step size. The sampled QAOA path uses
the gate-wise shift plan.

## Work, monitoring, and returned parameters

All callback work is traced by purpose: optimization, gradient, monitoring, and
calibration. Automatic objective-based calibration is disabled, so calibration
usage is explicitly zero; adding calibration later requires charging its calls.
SPSA uses 2q estimates per complete gradient for q perturbation pairs. Adam uses
every request in its gradient plan. Each complete SPSA/Adam update adds one
monitoring evaluation at the updated vector, and each run first measures its
initial vector. COBYLA's own evaluations supply its search history; no additional
unreported forward evaluations are performed. Trace entries pair losses with the
parameters actually evaluated, with no extra calls just for plotting.

One `gradient_evaluations` increment denotes one completed gradient estimate;
partial work on a failed gradient still contributes its objective/circuit/shot
counts, with no completed gradient increment. The returned result is the final
monitored iterate for SPSA/Adam, or the best successfully evaluated point for
COBYLA. It does not report a pre-update cost as the updated point's cost, or pick
the lowest perturbed SPSA probe as an unreported alternative optimizer. Reaching
limits is a termination reason, not proof of convergence. Never use ARI or
Silhouette to select an optimizer's returned vector.

`OptimizerRun.result` is the unchanged shared `OptimizerResult`; `.to_dict()` also
includes configuration, versions, initial vector, restart index, resource bounds,
gradient metadata, per-purpose totals, update count, actual elapsed time, and trace.
The `trace_elapsed_seconds` array gives one measured timestamp per trace event,
relative to the start of optimization. Objective timestamps mark completion of
the callback and include simulation and elapsed adapter work. Timing is stored
separately from the numerical trace.
Resource-accounting certainty is explicit. Passing `.result` to
`tracker.record_optimizer` charges its complete totals once; do not also charge
its internal trace requests. Unknown consumption is not eligible for comparison.

## Seeds, resets, restarts, and later comparisons

Every call creates fresh optimizer state, including Adam's zero moments/timestep
and SPSA's local RNG. Objective sampling RNGs belong to the provider: create a
fresh objective for independent runs rather than reusing a stateful callback.
The restart helper calls a provider factory with recorded deterministic seeds and
charges every restart to one shared budget. Separate optimizer/provider seeds are
derived from the restart root seed and recorded. Initial vectors are explicit; there
are no hidden restarts or label-guided parameter choices. It stops after an
accounting failure rather than treating unknown consumption as free remaining
budget. Final candidate selection uses an explicitly declared loss convention;
fresh finite-shot assessment of a selected candidate belongs to separate final
evaluation, with its own resource/time accounting.

Compare loss trajectories using consumed objective evaluations, shots, and
runtime. Fix the objective, parameter order, initial vectors, measurement
allocation, budget, and execution condition. With noise, report repeated
independent attempts, including failures. Account for ZNE and fixed-parameter
noise diagnostics separately from optimization.

The [end-to-end comparison](end_to_end_comparison.md) from Issue #40 uses
COBYLA for QAOA, with exact training expectations and finite-shot final sampling.

## Matched WDBC optimizer study (Issue #48)

[Notebook 16](../notebooks/16_optimizer_comparison.ipynb) runs COBYLA, first-order
SPSA, and Adam through `run_qaoa_experiment`. The declared protocol and all
optimizer settings are in [optimizer_comparison.json](../configs/optimizer_comparison.json).
Use the project notebook kernel and the checksum-matched WDBC file.

| Control | Declared setting |
|---|---|
| Observation sets | Eight rows per subset selected without diagnoses. Seed 48 is for development. Seeds 4801 and 4802 are reserved for evaluation. The notebook checks that the three sets are disjoint. |
| Clustering input | Z-score scaling and two classical PCA components fitted on each selected subset, followed by the same full RBF graph and median bandwidth. |
| Objective and initialization | Similarity cut plus balance penalty with λ = 1, depth p = 1, and starting angles (0.2, 0.2). |
| Evaluation | Silhouette on shared scaled original features using a scaler fitted on all unlabeled WDBC rows. Diagnose agreement with ARI after clustering. Development runs omit reference diagnoses. |
| Training conditions | Separate exact-expectation and ideal finite-shot runs. Both allow up to 400 charged evaluations. Exact training uses no shots. Sampled training uses 256 shots per evaluation and caps training at 102,400 shots. |
| Final assessment | Reserve 1,024 fresh shots per attempt. Decode the lowest-cost sampled two-group partition with the shared QAOA selection rule. |
| Repetitions | Two separate optimizer and QAOA seed pairs per evaluation subset. Derive each pair's run seeds from that pair and the subset seed. Pair them across methods and conditions. QAOA derives separate training and final sampling seeds. Exact training is deterministic for COBYLA and Adam at the same start; their repeat final samples still vary. |

Set `QCLUSTER_OPTIMIZER_PHASE=development` before launching the kernel to run the
development subset with one repeat pair in both conditions. Default execution
uses the reserved subsets with both pairs, for 24 attempts. Use only development
instances for tuning, then freeze any changes to the configuration before
evaluation. The notebook snapshots the configuration and records its checksum
with each run.

The largest planned circuit has 36 parameterized gates and 72 shifted
evaluations per Adam gradient. One initial evaluation and five complete updates,
each with 72 shifts and one monitoring call, consume 366 evaluations. Before
running, the notebook checks the actual graph's gradient plan against both caps.
There are no automatic restarts. Report unused budget when a method stops early
or the remaining budget cannot cover another complete update.

The convergence plots use the recorded optimization or monitoring points and
their cumulative objective evaluations, circuits, shots (sampled training), and
measured optimizer wall time. Resource counters include all charged probes and
shifted circuits even though those points are excluded from the plotted curves.
Elapsed optimizer time measures classical simulation and adapter overhead. Final
sampling, evaluation metrics, and exact enumeration sit outside those curves.

The attempt table separates the measured training objective, sampled final mean,
exact expectation at returned angles, and selected-assignment cost. The exact
expectation reuses the probabilities computed for final sampling. A separate
diagnostic enumerates assignments once per subset with the matching graph and
penalty, records its own time and work, and reports both unconstrained and
two-group optima. Only valid selected assignments are compared to the two-group
optimum. An unavailable metric stays null with its reason.

Each session writes v1 records, attempt and summary CSVs, convergence data and
plots, and the exact diagnostics under ignored `results/optimizer_comparison/`.
Summaries group by training condition and optimizer and retain valid, invalid,
and failed counts. The two reserved subsets support a descriptive comparison of
small simulated instances.
