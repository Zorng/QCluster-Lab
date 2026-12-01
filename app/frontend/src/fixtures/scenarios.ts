// Dev-only data sets for the break-ui pass (Issue #25). They enter through the same boundary as
// the demo data (the fixture API), never by editing components. Every worst-case value is either
// realistic for this system or the limit from the contract; nothing is random filler.
//   worst  — realistic extremes mixed across runs (long errors, negative ARI, singleton, deep QAOA,
//            max seed, no git info, unknown method, a lost run, 569-sample run, 300 problems)
//   empty  — no saved runs
//   one    — one saved run, and a comparison of one run
//   huge   — 1,000 saved runs (the list is unpaginated in the UI)

import type { FixtureData, RunIndex, Scenario } from "../api/fixtureClient";
import type { DatasetValidation, RunEnvelope, RunSummaryRow } from "../api/types";
import worstRuns from "./worst_case_runs.json";

const MAX_SEED = 4294967295; // largest unsigned 32-bit seed the Python configs accept

function clone<T>(value: T): T {
  return structuredClone(value);
}

/** The summary row the API would return for a record (the subset of summary_rows the UI reads). */
function rowFor(run: RunEnvelope): RunSummaryRow {
  const r = run.record;
  return {
    run_id: r.run_id, kind: r.kind, method: run.method, dataset: r.dataset.id, status: r.status,
    valid: r.validity.valid, reason: r.failure_reason ?? r.validity.reason,
    end_to_end_seconds: r.timing.end_to_end_seconds, shots: r.resources.total.shots,
    metric_silhouette: r.metrics.silhouette?.value ?? null, metric_silhouette_reason: r.metrics.silhouette?.reason ?? null,
    metric_ari: r.metrics.ari?.value ?? null, metric_ari_reason: r.metrics.ari?.reason ?? null,
  };
}

function variant(base: RunEnvelope, suffix: string, edit: (run: RunEnvelope) => void): RunEnvelope {
  const run = clone(base);
  run.run_id = run.record.run_id = `${base.run_id.slice(0, 20)}${suffix}`;
  edit(run);
  return run;
}

function worst(demo: FixtureData): FixtureData {
  const demoRuns = [...demo.runs.values()];
  const byMethod = (m: string) => demoRuns.find((r) => r.method === m)!;
  const failedBase = demoRuns.find((r) => r.record.status === "failed")!;
  const invalidBase = demoRuns.find((r) => r.record.status === "completed" && r.record.validity.valid === false)!;

  const deepQaoa = variant(byMethod("qaoa"), "deepqaoa0p10", (run) => {
    const r = run.record;
    const q = r.outputs.qaoa!;
    q.circuit.p = 10;
    q.final_sampling!.shots = 1_000_000;
    q.final_sampling!.valid_shots = 999_998;
    q.final_sampling!.selected!.count = 1;
    q.final_sampling!.most_frequent.count = 48_213;
    q.final_sampling!.sampled_mean_cost = 1234567.891;
    r.configuration.optimizer = { method: "spsa" };
    r.configuration.budget = { max_objective_evaluations: 2000, max_shots: 16_384_000 };
    r.outputs.optimizer = { termination_reason: "budget_exhausted_before_complete_work_unit",
      resources: { objective_evaluations: 2000, circuit_executions: 2000, shots: 16_384_000, gradient_evaluations: 999 } };
    r.resources.training = { objective_evaluations: 2000, circuit_executions: 2000, shots: 16_384_000, gradient_evaluations: 999 };
    r.resources.final = { objective_evaluations: 0, circuit_executions: 1, shots: 1_000_000, gradient_evaluations: 0 };
    r.resources.total = { objective_evaluations: 2000, circuit_executions: 2001, shots: 17_384_000, gradient_evaluations: 999 };
    r.timing.end_to_end_seconds = 5432.1;
    r.timing.components_seconds = { preprocessing: 0.0012, graph: 0.0019, qaoa_training_with_parameter_shift_gradients: 5401.7, final_sampling: 30.4 };
    r.seeds = { qaoa_root: MAX_SEED, optimization_sampling: MAX_SEED - 1, final_sampling: 0, optimizer: null };
    r.code = { commit: null, dirty: null };
  });

  const oddSpectral = variant(byMethod("spectral"), "singletonneg", (run) => {
    const r = run.record;
    r.metrics.ari = { value: -0.0412, reason: null };          // ARI is negative when agreement is below chance
    r.metrics.silhouette = { value: 0.0018, reason: null };
    r.outputs.partition = { ...r.outputs.partition!, cluster_sizes: { 0: 11, 1: 1 }, singleton_count: 1 };
    r.outputs.solver = { ...r.outputs.solver!, labels: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] };
  });

  const failed = variant(failedBase, "longerror000", (run) => {
    const reason = "ObjectiveFailure: PennyLane device default.qubit raised MemoryError while allocating the "
      + "2^20 statevector: /home/runner/work/QCluster-Lab/QCluster-Lab/.venv/lib/python3.11/site-packages/"
      + "pennylane/devices/qubit/apply_operation.py:412";
    run.record.failure_reason = reason;
    run.record.validity = { valid: false, reason };
  });

  const invalid = variant(invalidBase, "onegroupmsg0", (run) => {
    const reason = "ValueError: Number of labels is 1. Valid values are 2 to n_samples - 1 (inclusive)";
    run.record.metrics.silhouette = { value: null, reason };
    run.record.metrics.ari = { value: null, reason: "invalid_or_failed_partition" };
  });

  const future = variant(byMethod("kmeans"), "futuremethod", (run) => {
    run.method = "qaoa_warm_start";                              // a method this UI version does not know yet
    run.record.configuration.method = "qaoa_warm_start";
    run.record.dataset.sha256 = null;
  });

  const lost = variant(byMethod("kmeans"), "lostrun00000", (run) => {
    run.state = "lost";
  });

  const fullDataset = (worstRuns as unknown as RunEnvelope[])[0];   // a real K-Means run on all 569 rows
  const extra = [deepQaoa, oddSpectral, failed, invalid, future, lost, fullDataset];
  const runs: RunIndex = new Map([...demo.runs, ...extra.map((r) => [r.run_id, r] as const)]);

  const longName = "WDBC breast cancer (UCI) — re-downloaded 2026-11-28 for the Q4 evaluation round, checksum-verified copy";
  const wdbc = demo.validations.wdbc;
  const broken = clone(demo.validations["wdbc-missing-value-demo"]);
  broken.problems = Array.from({ length: 300 }, (_, i) => ({
    row: 17 + i, column: "mean_texture", code: "missing_value",
    message: `Row ${17 + i}: missing or nonnumeric feature. Missing values are rejected; there is no imputation.`,
  }));
  const validations: Record<string, DatasetValidation> = {
    ...demo.validations, "wdbc-missing-value-demo": broken,
    "wdbc-q4-recheck": { ...clone(wdbc), dataset_id: "wdbc-q4-recheck", source: { ...wdbc.source, name: longName } },
  };

  return {
    runs,
    summaries: [...extra.map(rowFor), ...demo.summaries],
    validations,
    datasets: [...demo.datasets, { dataset_id: "wdbc-q4-recheck", name: longName, license: "CC BY 4.0", n_rows: 569 }],
    comparisons: [
      { comparison_id: "cmp-worst", subset_seed: 0,
        runs: [deepQaoa, oddSpectral, future, lost, fullDataset].map((r) => ({ method: r.method === "qaoa_warm_start" ? "kmeans" : r.method, run_id: r.run_id })) },
      ...demo.comparisons,
    ],
  };
}

function huge(demo: FixtureData): FixtureData {
  const base = demo.summaries;
  const summaries = Array.from({ length: 1000 }, (_, i) => {
    const row = base[i % base.length];
    return { ...row, run_id: `run-${(0x1000000 + i * 7919).toString(16).padStart(32, "0")}` };
  });
  return { ...demo, summaries };
}

export function applyScenario(demo: FixtureData, scenario: Scenario): FixtureData {
  switch (scenario) {
    case "worst": return worst(demo);
    case "empty": return { ...demo, summaries: [] };
    case "one": {
      const first = demo.comparisons[0];
      return { ...demo, summaries: demo.summaries.slice(0, 1),
        comparisons: [{ ...first, runs: first.runs.slice(0, 1) }] };
    }
    case "huge": return huge(demo);
    default: return demo;
  }
}
