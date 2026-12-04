// Fixture implementation of the API adapter (Issue #25). It replays real run records
// exported by scripts/export_fixtures.py and executes nothing. It applies the same request
// checks the contract asks the backend to apply, so the UI meets realistic errors.

import capabilitiesJson from "../fixtures/capabilities.json";
import comparisonsJson from "../fixtures/comparisons.json";
import datasetsJson from "../fixtures/datasets.json";
import validationJson from "../fixtures/dataset_validation.json";
import summariesJson from "../fixtures/run_summaries.json";
import {
  ApiError,
  FIT_EXPORT,
  type ApiClient,
  type Capabilities,
  type Comparison,
  type DatasetSummary,
  type DatasetValidation,
  type ExportFile,
  type JobState,
  type RunEnvelope,
  type NoiseCondition,
  type RunStatus,
  type RunSummaryRow,
  type SubmitRequest,
  type StudyDetail,
  type StudyKind,
  type StudyKindEntry,
  type SubmitResponse,
  BUNDLE_EXPORTS, type BundleRun, type DownloadedBundle, type Receipt, type ResultBundle,
  type BundleDiagnostic, type Diagnostic, type ZneRecord, type ZneRequest,
} from "./types";
import { sha256Hex } from "../storage/digest";

const capabilities = capabilitiesJson as Capabilities;
export type RunIndex = Map<string, RunEnvelope>;
export type FixtureComparison = {
  comparison_id: string; subset_seed: number | null; noise?: boolean; optimizers?: boolean;
  /** Retained dimension of a saved quantum-assisted PCA submission (#71/#72). */
  quantum_pca?: number;
  /** Retained dimension of a saved classical-versus-quantum PCA comparison (#78). */
  compare_pca?: number;
  runs: { method: string; run_id: string; representation?: string | null }[];
};

/** Real Notebook 16 records: one matched COBYLA / SPSA / Adam set (scripts/export_optimizer_fixtures.py). */
type OptimizerFixtures = { comparison: FixtureComparison; runs: RunEnvelope[]; exports: Record<string, Record<string, string>> };
let optimizerCache: Promise<OptimizerFixtures> | null = null;
/** A real live quantum-assisted PCA run at k = 2 and 4 (scripts/export_quantum_pca_fixtures.py). */
type QuantumPcaFixtures = OptimizerFixtures & { comparisons: FixtureComparison[]; fits: Record<string, unknown> };
let quantumPcaCache: Promise<QuantumPcaFixtures> | null = null;
function loadQuantumPcaRuns() {
  quantumPcaCache ??= import("../fixtures/quantum_pca_runs.json").then((m) => m.default as unknown as QuantumPcaFixtures);
  return quantumPcaCache;
}
/** Real live classical-versus-quantum PCA comparisons at k = 2 and 4 (scripts/export_pca_comparison_fixtures.py). */
let pcaComparisonCache: Promise<QuantumPcaFixtures> | null = null;
function loadPcaComparisonRuns() {
  pcaComparisonCache ??= import("../fixtures/pca_comparison_runs.json").then((m) => m.default as unknown as QuantumPcaFixtures);
  return pcaComparisonCache;
}
/** Real #83 diagnostics computed by the live API from the fixture QAOA runs (scripts/export_zne_fixtures.py). */
let zneCache: Promise<Record<string, ZneRecord>> | null = null;
function loadZne() {
  zneCache ??= import("../fixtures/zne_diagnostics.json").then((m) => (m.default as unknown as { by_source: Record<string, ZneRecord> }).by_source);
  return zneCache;
}
const isDiagnostic = (id: string) => id.startsWith("zne-");
/** Every saved fit record, by representation ID (representation_fit.json). */
async function loadFits(): Promise<Record<string, unknown>> {
  const [quantum, paired] = await Promise.all([loadQuantumPcaRuns(), loadPcaComparisonRuns()]);
  return { ...quantum.fits, ...paired.fits };
}

function loadOptimizerRuns() {
  optimizerCache ??= import("../fixtures/optimizer_runs.json").then((m) => m.default as unknown as OptimizerFixtures);
  return optimizerCache;
}

/** The paired-study condition of a QAOA run, read from its own execution block. */
export function conditionOf(run: RunEnvelope): NoiseCondition {
  const { gate, readout } = noiseFlags(run);
  return gate && readout ? "gate_and_readout" : gate ? "gate" : readout ? "readout" : "ideal";
}

/** Which noise models a saved run used, read from its own execution block. */
export function noiseFlags(run: RunEnvelope): { gate: boolean; readout: boolean } {
  const noise = run.record.configuration.execution?.noise;
  return { gate: !!noise?.gate, readout: !!noise?.readout };
}

/** Everything the fixture API serves. A dev-only scenario (src/fixtures/scenarios.ts) can replace parts of it. */
export interface FixtureData {
  runs: RunIndex;
  summaries: RunSummaryRow[];
  validations: Record<string, DatasetValidation>;
  datasets: DatasetSummary[];
  comparisons: FixtureComparison[];
}

/** Dev-only data sets for the break-ui toggle: realistic worst case, empty, one run, 1,000 runs. */
export type Scenario = "demo" | "worst" | "empty" | "one" | "huge";

// The saved records and exported files are large, so each loads on first use, as its own chunk.
let demoCache: Promise<FixtureData> | null = null;
function loadDemo(): Promise<FixtureData> {
  demoCache ??= Promise.all([import("../fixtures/runs.json"), loadOptimizerRuns(), loadQuantumPcaRuns(), loadPcaComparisonRuns()]).then(([m, optimizers, quantum, paired]) => ({
    runs: new Map([...(m.default as unknown as RunEnvelope[]), ...optimizers.runs, ...quantum.runs, ...paired.runs].map((run) => [run.run_id, run])),
    summaries: summariesJson as RunSummaryRow[],
    validations: validationJson as Record<string, DatasetValidation>,
    datasets: (datasetsJson as { datasets: DatasetSummary[] }).datasets,
    comparisons: [...(comparisonsJson as FixtureComparison[]), optimizers.comparison, ...quantum.comparisons, ...paired.comparisons],
  }));
  return demoCache;
}
let exportsCache: Promise<Record<string, Record<string, string>>> | null = null;
type StudyFixtures = { kinds: StudyKindEntry[]; details: Record<string, StudyDetail> };
type StudyArtifacts = Record<string, Record<string, { media: string; text?: string; base64?: string }>>;
let studiesCache: Promise<{ real: StudyFixtures; edge: StudyFixtures }> | null = null;
let studyArtifactsCache: Promise<StudyArtifacts> | null = null;

/** Saved-study fixtures (#65): the backend's reader run over trimmed real exports. Loaded on first use. */
function loadStudies() {
  studiesCache ??= import("../fixtures/studies.json").then((m) => m.default as unknown as { real: StudyFixtures; edge: StudyFixtures });
  return studiesCache;
}

function loadStudyArtifacts() {
  studyArtifactsCache ??= import("../fixtures/study_artifacts.json").then((m) => m.default as StudyArtifacts);
  return studyArtifactsCache;
}

function loadExports() {
  exportsCache ??= Promise.all([import("../fixtures/exports.json"), loadOptimizerRuns(), loadQuantumPcaRuns(), loadPcaComparisonRuns()])
    .then(([m, optimizers, quantum, paired]) => ({ ...(m.default as Record<string, Record<string, string>>), ...optimizers.exports, ...quantum.exports, ...paired.exports }));
  return exportsCache;
}

/** Stage shown while a replayed run is "running", taken from the record's own timed stages. */
function runningStage(envelope: RunEnvelope): string | null {
  const stages = Object.keys(envelope.record.timing.components_seconds ?? {});
  return stages.length ? stages[stages.length - 1] : null;
}

export interface FixtureClientOptions {
  /** Simulated network latency in milliseconds (0 in tests). */
  delayMs?: number;
  /** Dev-only data set; "demo" (the default) is the real exported records. */
  scenario?: Scenario;
}

export class FixtureApiClient implements ApiClient {
  readonly mode = "fixture" as const;
  private readonly delayMs: number;
  /** Replay progress is kept per submitted comparison, because every submission replays the same saved runs. */
  private readonly comparisons = new Map<string, { runIds: string[]; submittedAt: string; steps: Map<string, number> }>();
  /** The most recent comparison each run was replayed in, for GET /runs/{id}/status. */
  private readonly latestComparison = new Map<string, string>();
  private readonly idempotency = new Map<string, { body: string; response: SubmitResponse }>();
  /** #77 in fixture mode: a job token per comparison, and the digest of each received bundle. */
  private readonly tokens = new Map<string, string>();
  private readonly received = new Map<string, { sha: string; at: string }>();
  private counter = 0;
  readonly scenario: Scenario;
  private dataCache: Promise<FixtureData> | null = null;

  constructor(options: FixtureClientOptions = {}) {
    this.delayMs = options.delayMs ?? 400;
    this.scenario = options.scenario ?? "demo";
  }

  private data(): Promise<FixtureData> {
    // `import.meta.env.DEV` is a build-time constant, so production builds drop the scenario chunk.
    this.dataCache ??= !import.meta.env.DEV || this.scenario === "demo"
      ? loadDemo()
      : Promise.all([loadDemo(), import("../fixtures/scenarios")]).then(([demo, s]) => s.applyScenario(demo, this.scenario));
    return this.dataCache;
  }

  private async delay(): Promise<void> {
    if (this.delayMs > 0) await new Promise((resolve) => setTimeout(resolve, this.delayMs));
  }

  /** JSON responses are copies, so callers cannot change the shared fixtures. */
  private async respond<T>(value: T): Promise<T> {
    await this.delay();
    return structuredClone(value);
  }

  private fail(status: number, code: string, message: string, extra: Partial<ApiError["body"]> = {}): never {
    throw new ApiError(status, { code, message, ...extra });
  }

  private envelope(runs: RunIndex, runId: string): RunEnvelope {
    const found = runs.get(runId);
    if (!found) this.fail(404, "run_not_found", `No run ${runId}.`);
    return found;
  }

  getCapabilities() {
    return this.respond(capabilities);
  }

  async listDatasets() {
    return this.respond((await this.data()).datasets);
  }

  async validateDataset(datasetId: string) {
    const result = (await this.data()).validations[datasetId];
    if (!result) this.fail(404, "dataset_not_found", `No prepared dataset ${datasetId}.`);
    return this.respond(result);
  }

  /** The contract's server-side checks: the UI checks too, but the API must not trust it. */
  private check(request: SubmitRequest, data: FixtureData): void {
    const dataset = data.validations[request.dataset_id];
    if (!dataset) this.fail(404, "dataset_not_found", `No prepared dataset ${request.dataset_id}.`);
    if (!dataset.valid) this.fail(422, "invalid_field", "The dataset failed validation.", { field: "dataset_id" });
    const known = dataset.features.map((f) => f.name);
    for (const feature of request.features ?? []) {
      if (feature === dataset.reference?.name) {
        this.fail(422, "reference_column_as_feature", "The diagnosis is evaluation-only and cannot be a feature.",
          { field: "features", value: feature });
      }
      if (!known.includes(feature)) this.fail(422, "unknown_feature", `Unknown feature ${feature}.`, { field: "features", value: feature });
    }
    const metrics = request.evaluation?.metrics ?? [];
    if (metrics.includes("ari") && !metrics.includes("silhouette")) {
      this.fail(422, "invalid_field", "ARI is scored in the shared evaluation space, where the package always reports "
        + "Silhouette too: keep Silhouette selected, or deselect both", { field: "evaluation.metrics" });
    }
    const n = request.subset.n_samples;
    const { min, max } = capabilities.limits.n_samples;
    if (!Number.isInteger(n) || n < min || n > max) {
      this.fail(422, "limit_exceeded", `Subset size must be from ${min} to ${max}.`, { field: "subset.n_samples", limit: max, value: n });
    }
    if (request.methods.length === 0) this.fail(422, "invalid_field", "Select at least one method.", { field: "methods" });
    for (const entry of request.methods) {
      const option = capabilities.options.find((o) => o.area === "method" && o.id === entry.method);
      if (!option) this.fail(422, "invalid_field", `Unknown method ${entry.method}.`, { field: "methods" });
      if (option.status !== "supported") {
        this.fail(501, "capability_planned", option.reason ?? `${entry.method} is not available.`, { field: "methods" });
      }
      const qaoaMax = option.limits?.n_samples?.max;
      if (qaoaMax !== undefined && n > qaoaMax) {
        this.fail(422, "limit_exceeded", `QAOA needs at most ${qaoaMax} samples (one qubit per sample).`,
          { field: "subset.n_samples", limit: qaoaMax, value: n });
      }
      if (entry.noise && (entry.noise.gate || entry.noise.readout)) {
        if (entry.noise.gate && (!entry.parameters || entry.optimizer)) {
          this.fail(422, "noise_requires_frozen_angles", "Gate noise runs at fixed angles; send `parameters`, not an optimizer.",
            { field: "methods.parameters" });
        }
        for (const [on, id] of [[entry.noise.gate, "gate_noise"], [entry.noise.readout, "readout_noise"]] as const) {
          if (!on) continue;
          const cap = capabilities.options.find((o) => o.area === "execution" && o.id === id);
          if (!cap || cap.status !== "supported") this.fail(501, "capability_planned", cap?.reason ?? `${id} is not available.`, { field: "methods.noise" });
          const max = cap.limits?.n_samples?.max;
          if (max !== undefined && n > max) {
            this.fail(422, "limit_exceeded", `${id === "gate_noise" ? "Gate" : "Readout"} noise supports at most ${max} samples.`,
              { field: "subset.n_samples", limit: max, value: n });
          }
        }
      }
    }
  }

  async submitRuns(request: SubmitRequest, idempotencyKey: string): Promise<SubmitResponse> {
    const response = await this.submitReplay(request, idempotencyKey);
    if (!this.tokens.has(response.comparison_id)) {
      this.tokens.set(response.comparison_id, `fixture-${globalThis.crypto?.randomUUID?.() ?? Math.random().toString(16).slice(2)}`);
    }
    return { ...response, job_token: this.tokens.get(response.comparison_id) };
  }

  /** #83: replay the saved real diagnostic of a fixture QAOA run; anything else is refused with its reason. */
  async submitZne(request: ZneRequest, idempotencyKey: string): Promise<SubmitResponse> {
    if (!idempotencyKey) this.fail(422, "idempotency_key_required", "Idempotency-Key is required.", { field: "Idempotency-Key" });
    const body = `zne:${JSON.stringify(request)}`;
    const previous = this.idempotency.get(idempotencyKey);
    if (previous) {
      if (previous.body !== body) this.fail(409, "idempotency_conflict", "This key was already used with a different request.");
      return this.respond({ ...previous.response, job_token: this.tokens.get(previous.response.comparison_id) });
    }
    const repeats = request.repeats ?? 30;
    if (!Number.isInteger(repeats) || repeats < 1 || repeats > 30) this.fail(422, "invalid_field", "repeats must be from 1 to 30", { field: "repeats" });
    const source = (await this.data()).runs.get(request.source_run_id);
    if (!source) this.fail(404, "run_not_found", `No saved run ${request.source_run_id}.`, { field: "source_run_id" });
    if (source.method !== "qaoa") this.fail(422, "source_not_qaoa", "ZNE needs a QAOA run; this run used another method", { field: "source_run_id" });
    if (source.record.status !== "completed") this.fail(422, "source_not_completed", `the source run is ${source.record.status}, not completed`, { field: "source_run_id" });
    if (source.record.sample_ids.length > 8) {
      this.fail(422, "too_many_qubits", `the run has ${source.record.sample_ids.length} samples (qubits); the density-matrix simulator supports at most 8`, { field: "source_run_id" });
    }
    const saved = (await loadZne())[request.source_run_id];
    if (!saved || repeats !== 30) {
      this.fail(422, "no_fixture_example", "Fixture mode has no saved ZNE diagnostic for this run with these settings (30 repeats). The live API would run it.", { field: "source_run_id" });
    }
    const comparisonId = `cmp-fixture-${++this.counter}`;
    const id = saved.diagnostic_id;
    this.comparisons.set(comparisonId, { runIds: [id], submittedAt: new Date().toISOString(), steps: new Map([[id, 0]]) });
    this.latestComparison.set(id, comparisonId);
    this.tokens.set(comparisonId, `fixture-${globalThis.crypto?.randomUUID?.() ?? Math.random().toString(16).slice(2)}`);
    const response: SubmitResponse = { comparison_id: comparisonId, runs: [{ method: "zne_diagnostic", run_id: id, state: "queued" }],
                                       diagnostic_id: id, source_run_id: request.source_run_id };
    this.idempotency.set(idempotencyKey, { body, response });
    return this.respond({ ...response, job_token: this.tokens.get(comparisonId) });
  }

  async getDiagnostic(diagnosticId: string): Promise<Diagnostic> {
    const status = await this.diagnosticStatus(diagnosticId, null);
    return this.respond(status);
  }

  private async diagnosticStatus(id: string, comparisonId: string | null): Promise<Diagnostic> {
    const record = Object.values(await loadZne()).find((r) => r.diagnostic_id === id);
    if (!record) this.fail(404, "diagnostic_not_found", `No diagnostic ${id}.`);
    const cid = comparisonId ?? this.latestComparison.get(id) ?? null;
    const entry = cid ? this.comparisons.get(cid) : undefined;
    const step = entry?.steps.get(id) ?? 2;
    if (entry && step < 2) entry.steps.set(id, step + 1);
    const done = step >= 2;
    const failed = record.status === "failed";
    return { run_id: id, diagnostic_id: id, comparison_id: cid, method: "zne_diagnostic", source_run_id: record.source_run_id,
             state: step === 0 ? "queued" : !done ? "running" : failed ? "failed" : "completed", stage: step === 1 ? "simulation" : null,
             submitted_at: entry?.submittedAt ?? null, started_at: step >= 1 ? entry?.submittedAt ?? null : null,
             finished_at: done ? entry?.submittedAt ?? null : null, error: done && failed ? record.failure_reason : null,
             record: done ? record : null };
  }

  /** The bundle of a finished replayed comparison: the same shape the server sends, marked a demonstration. */
  async getBundle(comparisonId: string, jobToken: string): Promise<DownloadedBundle> {
    const bundle = await this.buildBundle(comparisonId, jobToken);
    const text = JSON.stringify(bundle);
    return this.respond({ text, sha256: await sha256Hex(text) });
  }

  async acknowledgeReceipt(comparisonId: string, jobToken: string, bundleSha256: string): Promise<Receipt> {
    const expected = await sha256Hex(JSON.stringify(await this.buildBundle(comparisonId, jobToken)));
    if (bundleSha256 !== expected) {
      this.fail(409, "bundle_mismatch", "This digest is not the bundle the server holds: download it again and save it before acknowledging.");
    }
    const previous = this.received.get(comparisonId);
    if (!previous) this.received.set(comparisonId, { sha: bundleSha256, at: new Date().toISOString() });
    const entry = this.received.get(comparisonId)!;
    return this.respond({ comparison_id: comparisonId, received_at: entry.at, bundle_sha256: entry.sha, duplicate: !!previous,
                          cleanup: { enabled: false, eligible: true } });
  }

  private async buildBundle(comparisonId: string, jobToken: string): Promise<ResultBundle> {
    const entry = this.comparisons.get(comparisonId);
    if (!entry) this.fail(404, "comparison_not_found", `No comparison ${comparisonId}.`);
    if (this.tokens.get(comparisonId) !== jobToken) {
      this.fail(403, "job_token_invalid", "Send the X-Job-Token returned when this comparison was submitted.");
    }
    const data = await this.data();
    const diagnosticStatuses = await Promise.all(entry.runIds.filter(isDiagnostic).map((id) => this.diagnosticStatus(id, comparisonId)));
    const statuses = entry.runIds.filter((id) => !isDiagnostic(id)).map((id) => this.status(data.runs, id, comparisonId));
    if ([...statuses, ...diagnosticStatuses].some((s) => !["completed", "failed", "lost"].includes(s.state))) {
      this.fail(409, "comparison_not_finished", "Runs are still in progress.");
    }
    const exports = await loadExports();
    const fits: Record<string, unknown> = {};
    const runs: BundleRun[] = [];
    for (const status of statuses) {
      const envelope = { ...this.envelope(data.runs, status.run_id), comparison_id: comparisonId };
      const fitId = envelope.representation_fit?.representation_id;
      if (fitId) fits[fitId] = (await loadFits())[fitId] ?? null;
      const files = Object.fromEntries(BUNDLE_EXPORTS.flatMap((name) => {
        const text = exports[status.run_id]?.[name];
        return text === undefined ? [] : [[name, text]];
      }));
      runs.push({ run_id: status.run_id, method: status.method, noise: status.noise ?? null, optimizer: status.optimizer ?? null,
                  representation: status.representation ?? null, state: status.state, error: status.error ?? null, submitted_at: status.submitted_at,
                  started_at: status.started_at, finished_at: status.finished_at, envelope, exports: files });
    }
    return { kind: "qcluster_result_bundle", bundle_version: 1, api_version: "1", comparison_id: comparisonId,
             submitted_at: entry.submittedAt, finished_at: entry.submittedAt, complete: true, runs, fits, demonstration: true,
             ...(diagnosticStatuses.length ? { diagnostics: diagnosticStatuses.map((d): BundleDiagnostic => ({
               diagnostic_id: d.diagnostic_id, source_run_id: d.source_run_id, state: d.state, error: d.error ?? null,
               submitted_at: d.submitted_at, started_at: d.started_at, finished_at: d.finished_at, record: d.record })) } : {}),
             ...(runs[0]?.envelope?.representation_comparison ? { representation_comparison: runs[0].envelope.representation_comparison } : {}) };
  }

  private async submitReplay(request: SubmitRequest, idempotencyKey: string): Promise<SubmitResponse> {
    if (!idempotencyKey) this.fail(422, "invalid_field", "Idempotency-Key is required.", { field: "Idempotency-Key" });
    const body = JSON.stringify(request);
    const previous = this.idempotency.get(idempotencyKey);
    if (previous) {
      if (previous.body !== body) this.fail(409, "idempotency_conflict", "This key was already used with a different request.");
      return this.respond(previous.response);
    }
    const data = await this.data();
    this.check(request, data);
    const runs = data.runs;
    // Replay saved examples. Frozen-angle or noisy QAOA requests replay the paired noise study (#49),
    // each entry matched to the run with the same noise models; everything else replays seed 7 or seed 0.
    if (request.preprocessing.pca_method === "quantum") return this.replayQuantumPca(request, data, idempotencyKey, body);
    if (request.preprocessing.pca_method === "compare") return this.replayPcaComparison(request, data, idempotencyKey, body);
    const optimized = request.methods.filter((m) => m.method === "qaoa" && !m.parameters);
    const frozenQaoa = request.methods.some((m) => m.method === "qaoa" && m.parameters);
    // Several optimizers, or any but COBYLA, replay the saved optimizer set (Notebook 16), matched per entry.
    const optimizerMode = !frozenQaoa && (optimized.length > 1 || optimized.some((m) => m.optimizer?.method !== "cobyla"));
    const noiseStudy = data.comparisons.find((c) => c.noise);
    const optimizerSet = data.comparisons.find((c) => c.optimizers);
    const example = data.comparisons.find((c) => !c.noise && !c.optimizers && !c.quantum_pca && !c.compare_pca && c.subset_seed === (request.subset.seed === 7 ? 7 : 0))
      ?? data.comparisons.find((c) => !c.noise && !c.optimizers && !c.quantum_pca && !c.compare_pca);
    const label = (m: SubmitRequest["methods"][number]) => {
      if (m.method !== "qaoa") return m.method;
      const noise = m.noise && (m.noise.gate || m.noise.readout)
        ? `${[m.noise.gate && "gate", m.noise.readout && "readout"].filter(Boolean).join(" + ")} noise` : null;
      if (m.parameters) return `QAOA (${noise ?? "ideal"}, frozen angles)`;
      const optimizer = typeof m.optimizer?.method === "string" ? `${m.optimizer.method.toUpperCase()} optimizer` : "optimized";
      return `QAOA (${[optimizer, noise ?? (optimizerMode ? "ideal" : null)].filter(Boolean).join(", ")})`;
    };
    // Each entry must map to a saved run. A request the saved examples cannot answer is refused with
    // the entries named, never replayed as an empty or partial comparison.
    const runIds: string[] = [];
    const unmatched: string[] = [];
    for (const m of request.methods) {
      let id: string | undefined;
      const want = { gate: !!m.noise?.gate, readout: !!m.noise?.readout };
      const sameNoise = (r: RunEnvelope) => noiseFlags(r).gate === want.gate && noiseFlags(r).readout === want.readout;
      if (frozenQaoa) {
        // The noise study is its own subset (8 samples, seed 4801): only frozen-angle QAOA entries replay from it.
        id = m.method !== "qaoa" ? undefined : noiseStudy?.runs.map((r) => runs.get(r.run_id))
          .find((r) => r && r.record.configuration.parameters?.mode === "fixed" && sameNoise(r) && !runIds.includes(r.run_id))?.run_id;
      } else if (optimizerMode) {
        // Matched by optimizer and noise condition; the set is ideal QAOA on its own subset (8 samples, seed 4801).
        id = m.method !== "qaoa" ? undefined : optimizerSet?.runs.map((r) => runs.get(r.run_id))
          .find((r) => r && r.record.configuration.optimizer?.method === m.optimizer?.method && sameNoise(r)
            && !runIds.includes(r.run_id))?.run_id;
      } else {
        // No saved run was trained under noise, so a noisy optimized QAOA entry has no example to replay.
        const noisy = m.method === "qaoa" && (want.gate || want.readout);
        id = noisy ? undefined : example?.runs.find((r) => r.method === m.method && !runIds.includes(r.run_id))?.run_id;
      }
      if (id) runIds.push(id);
      else unmatched.push(label(m));
    }
    if (unmatched.length) {
      const why = frozenQaoa
        ? (!noiseStudy ? " This data set has no saved noise study."
          : request.methods.some((m) => m.method !== "qaoa")
            ? " The saved noise study has only frozen-angle QAOA runs on its own subset, so run other methods in a separate experiment." : "")
        : optimizerMode
          ? (!optimizerSet ? " This data set has no saved optimizer comparison."
            : " The saved optimizer comparison has ideal QAOA runs (COBYLA, SPSA, Adam) on its own subset, so run other methods or noise in a separate experiment.")
          : "";
      this.fail(422, "no_fixture_example",
        `Fixture mode has no saved example for: ${unmatched.join(", ")}.${why} The live API would run it.`, { field: "methods" });
    }
    return this.register(runIds, runs, idempotencyKey, body);
  }

  /** Queue replayed runs as one comparison and remember the response for the idempotency key. */
  private register(runIds: string[], runs: RunIndex, idempotencyKey: string, body: string) {
    const comparisonId = `cmp-fixture-${++this.counter}`;
    this.comparisons.set(comparisonId, {
      runIds, submittedAt: new Date().toISOString(), steps: new Map(runIds.map((id) => [id, 0])),
    });
    runIds.forEach((id) => this.latestComparison.set(id, comparisonId));
    const response: SubmitResponse = {
      comparison_id: comparisonId,
      runs: runIds.map((id) => ({ method: this.envelope(runs, id).method, run_id: id, state: "queued" as JobState })),
    };
    this.idempotency.set(idempotencyKey, { body, response });
    return this.respond(response);
  }

  /** Quantum-assisted PCA (#71/#72): replay the real live run with the same k, matched per method. */
  /** #78: every method on both representations, classical first, as the server orders them. */
  private replayPcaComparison(request: SubmitRequest, data: FixtureData, idempotencyKey: string, body: string) {
    const k = request.preprocessing.pca_components;
    const saved = data.comparisons.find((c) => c.compare_pca === k);
    const runIds: string[] = [];
    const unmatched: string[] = [];
    for (const branch of ["classical", "quantum"]) {
      for (const m of request.methods) {
        const plain = m.method !== "qaoa" || (!m.parameters && !m.noise && (m.optimizer?.method ?? "cobyla") === "cobyla");
        const id = !plain ? undefined : saved?.runs.find((r) => r.method === m.method && r.representation === branch && !runIds.includes(r.run_id))?.run_id;
        if (id) runIds.push(id);
        else if (branch === "classical") unmatched.push(m.method === "qaoa" ? "QAOA (with these settings)" : m.method);
      }
    }
    if (unmatched.length) {
      this.fail(422, "no_fixture_example", `Fixture mode has no saved PCA comparison example for: ${unmatched.join(", ")}`
        + (saved ? "." : ` at k = ${k}.`) + " Saved: K-Means, spectral and QAOA (COBYLA, ideal) at k = 2 and 4. The live API would run it.",
        { field: "methods" });
    }
    return this.register(runIds, data.runs, idempotencyKey, body);
  }

  private replayQuantumPca(request: SubmitRequest, data: FixtureData, idempotencyKey: string, body: string) {
    const k = request.preprocessing.pca_components;
    const saved = data.comparisons.find((c) => c.quantum_pca === k);
    const runIds: string[] = [];
    const unmatched: string[] = [];
    for (const m of request.methods) {
      // The saved runs are ideal, optimized (COBYLA) QAOA, K-Means and spectral clustering.
      const plain = m.method !== "qaoa" || (!m.parameters && !m.noise && (m.optimizer?.method ?? "cobyla") === "cobyla");
      const id = !plain ? undefined : saved?.runs.find((r) => r.method === m.method && !runIds.includes(r.run_id))?.run_id;
      if (id) runIds.push(id);
      else unmatched.push(m.method === "qaoa" ? "QAOA (with these settings)" : m.method);
    }
    if (unmatched.length) {
      this.fail(422, "no_fixture_example", `Fixture mode has no saved quantum-assisted PCA example for: ${unmatched.join(", ")}`
        + (saved ? "." : ` at k = ${k}.`) + " Saved: K-Means, spectral and QAOA (COBYLA, ideal) at k = 2 and 4. The live API would run it.",
        { field: "methods" });
    }
    return this.register(runIds, data.runs, idempotencyKey, body);
  }

  /**
   * Each poll advances a run within one replayed comparison: queued -> running (its last recorded
   * stage) -> its saved outcome. A run never submitted in this session is reported as finished.
   */
  private status(runs: RunIndex, runId: string, comparisonId: string | null): RunStatus {
    const envelope = this.envelope(runs, runId);
    const cid = comparisonId ?? this.latestComparison.get(runId) ?? null;
    const entry = cid ? this.comparisons.get(cid) : undefined;
    const step = entry?.steps.get(runId) ?? 2;
    if (entry && step < 2) entry.steps.set(runId, step + 1);
    const finished: JobState = envelope.state === "lost" ? "lost" : (envelope.record.status as JobState);
    const state: JobState = step === 0 ? "queued" : step === 1 ? "running" : finished;
    const submitted = entry?.submittedAt ?? null;
    return {
      run_id: runId, comparison_id: cid ?? envelope.comparison_id, method: envelope.method, state,
      noise: envelope.method === "qaoa" ? conditionOf(envelope) : null,
      optimizer: envelope.method === "qaoa" ? envelope.record.configuration.optimizer?.method ?? null : null,
      representation: envelope.representation_comparison ? envelope.representation_fit?.branch ?? null : null,
      // A quantum-assisted PCA submission's first run fits the representation first (the real stage name).
      stage: state === "running"
        ? (envelope.representation_fit && entry?.runIds[0] === runId ? "representation_fit" : runningStage(envelope)) : null,
      submitted_at: submitted, started_at: step >= 1 ? submitted : null, finished_at: step >= 2 ? submitted : null,
    };
  }

  async getComparison(comparisonId: string): Promise<Comparison> {
    const entry = this.comparisons.get(comparisonId);
    if (!entry) this.fail(404, "run_not_found", `No comparison ${comparisonId}.`);
    const { runs } = await this.data();
    const statuses: RunStatus[] = [];
    for (const id of entry.runIds) {
      if (isDiagnostic(id)) {
        const { record: _record, diagnostic_id: _id, ...status } = await this.diagnosticStatus(id, comparisonId);
        statuses.push(status);
      } else statuses.push(this.status(runs, id, comparisonId));
    }
    return this.respond({ comparison_id: comparisonId, runs: statuses });
  }

  async getRunStatus(runId: string) {
    return this.respond(this.status((await this.data()).runs, runId, null));
  }

  /** Fixture records are saved results, so they always exist; only the live API has incomplete runs. */
  async getRun(runId: string) {
    return this.respond(this.envelope((await this.data()).runs, runId));
  }

  async listRuns() {
    return this.respond((await this.data()).summaries);
  }

  /** The runner's own exported files (server paths removed); record.json is the envelope's record. */
  /** Demo data shows the real studies; "worst case" adds the failed / missing / malformed ones; "empty" none. */
  private async studies(): Promise<StudyFixtures> {
    const { real, edge } = await loadStudies();
    if (this.scenario === "empty") return { kinds: real.kinds.map((k) => ({ ...k, studies: [] })), details: {} };
    if (this.scenario !== "worst") return real;
    return {
      kinds: real.kinds.map((k, i) => ({ ...k, studies: [...k.studies, ...edge.kinds[i].studies] })),
      details: { ...real.details, ...edge.details },
    };
  }

  async listStudies() {
    return this.respond((await this.studies()).kinds);
  }

  async getStudy(kind: StudyKind, studyId: string) {
    const study = (await this.studies()).details[`${kind}/${studyId}`];
    if (!study) this.fail(404, "study_not_found", `No saved ${kind} study ${studyId}.`);
    return this.respond(study);
  }

  async getStudyArtifact(kind: StudyKind, studyId: string, path: string): Promise<Blob> {
    const study = (await this.studies()).details[`${kind}/${studyId}`];
    if (!study) this.fail(404, "study_not_found", `No saved ${kind} study ${studyId}.`);
    if (!study.artifacts.some((a) => a.path === path)) {
      this.fail(404, "artifact_not_found", `${path} is not a listed artifact of this study`);
    }
    const file = (await loadStudyArtifacts())[`${kind}/${studyId}`]?.[path];
    if (!file) {
      this.fail(404, "artifact_not_in_fixture", `${path} is not included in fixture mode (large files are left out); `
        + "it downloads in live mode.");
    }
    await this.delay();
    if (file.base64 !== undefined) {
      const bytes = Uint8Array.from(atob(file.base64), (c) => c.charCodeAt(0));
      return new Blob([bytes], { type: file.media });
    }
    return new Blob([file.text ?? ""], { type: file.media });
  }

  async exportFile(runId: string, file: ExportFile): Promise<Blob> {
    const envelope = this.envelope((await this.data()).runs, runId);
    const fitId = envelope.representation_fit?.representation_id;
    const text = file === "record.json"
      ? JSON.stringify(envelope.record, null, 1)
      : file === FIT_EXPORT
        ? (fitId ? JSON.stringify((await loadFits())[fitId] ?? null, null, 1) : undefined)
        : (await loadExports())[runId]?.[file];
    if (text === undefined) {
      const optimizerRun = (await loadOptimizerRuns()).runs.some((r) => r.run_id === runId);
      if (optimizerRun) this.fail(404, "artifact_not_in_fixture", `${file} is not included in fixture mode for this run; it downloads in live mode.`);
      this.fail(404, "run_incomplete", `${file} was not saved for this run.`);
    }
    await this.delay();
    return new Blob([text], { type: file.endsWith(".json") ? "application/json" : "text/csv" });
  }
}
