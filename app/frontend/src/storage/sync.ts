// Moving finished results from the server into this browser (#76, contract: "Result bundles, browser
// receipts and retention"). Order matters: download → check digest and schema → commit one IndexedDB
// transaction → only then acknowledge receipt. Any failure stops before the receipt and stays visible;
// the next attempt starts again from the download, so retrying is always safe.
import {
  ApiError, BUNDLE_EXPORTS, FIT_EXPORT, type ApiClient, type BundleRun, type Comparison, type ExportFile, type ResultBundle,
  type RunEnvelope, type RunStatus,
} from "../api/types";
import { describeError } from "../state/format";
import type { ExperimentEntry } from "../state/history";
import { sha256Hex } from "./digest";
import { BundleError, ExperimentStore, checkDownloaded, removalReason, type StoredExperiment } from "./experiments";

const TERMINAL = new Set(["completed", "failed", "lost"]);

export function newEntry(fields: Pick<StoredExperiment, "comparison_id" | "mode" | "submitted_at" | "summary" | "run_count" | "diagnostic_id">
  & { job_token: string | null; origin?: StoredExperiment["origin"] }): StoredExperiment {
  return { origin: "submitted", status: "pending", receipt: fields.job_token ? "pending" : "not_applicable", last_error: null,
           unavailable_reason: null, bundle_sha256: null, saved_at: null, demonstration: fields.mode === "fixture",
           provenance: null, ...fields };
}

/** Does this entry still need the server? */
export function needsSync(entry: StoredExperiment): boolean {
  return entry.status === "pending" || (entry.status === "saved" && !!entry.job_token && entry.receipt !== "confirmed");
}

/** One step for one experiment. Never throws: the outcome is written to the entry. */
export async function syncExperiment(api: ApiClient, store: ExperimentStore, entry: StoredExperiment): Promise<StoredExperiment> {
  const id = entry.comparison_id;
  try {
    if (entry.status === "saved") return await acknowledge(api, store, entry);
    let comparison: Comparison;
    try {
      comparison = await api.getComparison(id);
    } catch (error) {
      const reason = removalReason(error);
      if (reason) return await store.update(id, { status: "unavailable", unavailable_reason: reason, last_error: null, job_token: null });
      throw error;
    }
    if (!comparison.runs.every((run) => TERMINAL.has(run.state))) return entry;     // still running: nothing to save yet
    const { text, sha } = entry.job_token
      ? await download(api, id, entry.job_token)
      : await assemble(api, comparison);                                               // older entries: public endpoints
    const saved = await store.saveBundle(id, text, sha, { run_count: comparison.runs.length });
    return saved.job_token ? await acknowledge(api, store, saved) : saved;
  } catch (error) {
    const message = error instanceof BundleError ? error.message : describeError(error);
    return store.update(id, { last_error: message }).catch(() => ({ ...entry, last_error: message }));
  }
}

async function download(api: ApiClient, id: string, token: string): Promise<{ text: string; sha: string }> {
  let response;
  try {
    response = await api.getBundle(id, token);
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) throw new BundleError("The server is still finishing these runs.");
    throw error;
  }
  const { sha } = await checkDownloaded(response.text, response.sha256, id);
  return { text: response.text, sha };
}

/** Only after the browser transaction committed. A failed acknowledgement keeps the saved copy. */
async function acknowledge(api: ApiClient, store: ExperimentStore, entry: StoredExperiment): Promise<StoredExperiment> {
  if (!entry.job_token || !entry.bundle_sha256) return entry;
  try {
    await api.acknowledgeReceipt(entry.comparison_id, entry.job_token, entry.bundle_sha256);
    return await store.update(entry.comparison_id, { receipt: "confirmed", job_token: null, last_error: null });
  } catch (error) {
    if (error instanceof ApiError && error.status === 410) {
      // Removed after expiry before we could confirm: our saved copy is complete, nothing more to send.
      return store.update(entry.comparison_id, { receipt: "not_applicable", job_token: null, last_error: null });
    }
    return store.update(entry.comparison_id, { receipt: "failed", last_error: `Saved in this browser, but the server was not told yet: ${describeError(error)}` });
  }
}

/** For entries saved before #76 (no job token): rebuild a bundle from the public run endpoints. */
async function assemble(api: ApiClient, comparison: Comparison): Promise<{ text: string; sha: string }> {
  const runs: BundleRun[] = [];
  const fits: Record<string, unknown> = {};
  for (const status of comparison.runs) {
    let envelope: RunEnvelope | null = null;
    try {
      envelope = await api.getRun(status.run_id);
    } catch (error) {
      if (!(error instanceof ApiError && error.status === 404)) throw error;      // missing: reported, never invented
    }
    const exports: BundleRun["exports"] = {};
    if (envelope) {
      for (const name of BUNDLE_EXPORTS) {
        try { exports[name] = await (await api.exportFile(status.run_id, name)).text(); } catch { /* not saved for this run */ }
      }
      const fitId = envelope.representation_fit?.representation_id;
      if (fitId) {
        try { fits[fitId] = JSON.parse(await (await api.exportFile(status.run_id, FIT_EXPORT)).text()); } catch { /* fit missing */ }
      }
    }
    runs.push({ run_id: status.run_id, method: status.method, noise: status.noise ?? null, optimizer: status.optimizer ?? null,
                representation: status.representation ?? null,
                state: status.state, error: envelope ? status.error ?? null : status.error ?? "no saved record on the server",
                submitted_at: status.submitted_at, started_at: status.started_at, finished_at: status.finished_at, envelope, exports });
  }
  const bundle: ResultBundle = {
    kind: "qcluster_result_bundle", bundle_version: 1, api_version: "1", comparison_id: comparison.comparison_id,
    submitted_at: comparison.runs[0]?.submitted_at ?? null, finished_at: null, complete: runs.every((r) => r.envelope !== null),
    runs, fits, assembled_by_browser: true, ...(api.mode === "fixture" ? { demonstration: true } : {}),
  };
  const text = JSON.stringify(bundle);
  return { text, sha: await sha256Hex(text) };
}

/** Entries from the pre-#76 localStorage list, added once as pending (their results are fetched if still there). */
export async function migrateLegacy(store: ExperimentStore, legacy: ExperimentEntry[]): Promise<number> {
  let added = 0;
  for (const old of legacy.filter((e) => e.mode === store.mode)) {
    if (await store.get(old.comparison_id)) continue;
    await store.put(newEntry({ comparison_id: old.comparison_id, mode: old.mode, submitted_at: old.submitted_at, summary: old.summary,
                               run_count: old.run_count, job_token: null, origin: "migrated" }));
    added += 1;
  }
  return added;
}

// ---- reading a stored bundle as if it were the API -------------------------------------------------
/** Serves one stored experiment's runs, records and exports with no server; anything else goes to `inner`. */
export function bundleClient(bundle: ResultBundle, inner: ApiClient): ApiClient {
  const byId = new Map(bundle.runs.map((run) => [run.run_id, run]));
  const status = (run: BundleRun): RunStatus => ({
    run_id: run.run_id, comparison_id: bundle.comparison_id, method: run.method, noise: run.noise, optimizer: run.optimizer,
    representation: (run.representation ?? null) as RunStatus["representation"], state: run.state, stage: null, submitted_at: run.submitted_at, started_at: run.started_at, finished_at: run.finished_at,
    error: run.envelope ? run.error : run.error ?? "no record was saved",
  });
  const missing = (runId: string): never => {
    throw new ApiError(404, { code: "run_not_in_bundle", message: `Run ${runId} is not part of this saved experiment.` });
  };
  return {
    ...inner,
    mode: inner.mode,
    getCapabilities: () => inner.getCapabilities(),
    listDatasets: () => inner.listDatasets(),
    validateDataset: (id) => inner.validateDataset(id),
    submitRuns: (request, key) => inner.submitRuns(request, key),
    listRuns: () => inner.listRuns(),
    listStudies: () => inner.listStudies(),
    getStudy: (kind, id) => inner.getStudy(kind, id),
    getStudyArtifact: (kind, id, path) => inner.getStudyArtifact(kind, id, path),
    getBundle: (id, token) => inner.getBundle(id, token),
    acknowledgeReceipt: (id, token, sha) => inner.acknowledgeReceipt(id, token, sha),
    async getComparison() {
      return { comparison_id: bundle.comparison_id, runs: [...bundle.runs.map(status), ...(bundle.diagnostics ?? []).map((d): RunStatus => ({
        run_id: d.diagnostic_id, comparison_id: bundle.comparison_id, method: "zne_diagnostic", source_run_id: d.source_run_id, state: d.state,
        stage: null, submitted_at: d.submitted_at, started_at: d.started_at, finished_at: d.finished_at, error: d.error }))] };
    },
    async getDiagnostic(diagnosticId) {
      const d = (bundle.diagnostics ?? []).find((x) => x.diagnostic_id === diagnosticId);
      if (!d) throw new ApiError(404, { code: "diagnostic_not_in_bundle", message: `Diagnostic ${diagnosticId} is not part of this saved experiment.` });
      return { run_id: d.diagnostic_id, diagnostic_id: d.diagnostic_id, comparison_id: bundle.comparison_id, method: "zne_diagnostic",
               source_run_id: d.source_run_id, state: d.state, stage: null, submitted_at: d.submitted_at, started_at: d.started_at,
               finished_at: d.finished_at, error: d.error, record: d.record };
    },
    submitZne: (request, key) => inner.submitZne(request, key),
    async getRunStatus(runId) { return status(byId.get(runId) ?? missing(runId)); },
    async getRun(runId) {
      const run = byId.get(runId) ?? missing(runId);
      if (!run.envelope) throw new ApiError(404, { code: "run_incomplete", message: `Run ${runId} ended without a record: ${run.error ?? "no reason saved"}.` });
      return run.envelope;
    },
    async exportFile(runId, file: ExportFile) {
      const run = byId.get(runId) ?? missing(runId);
      if (!run.envelope) throw new ApiError(404, { code: "run_incomplete", message: `Run ${runId} has no saved record.` });
      let text: string | undefined;
      if (file === "record.json") text = JSON.stringify(run.envelope.record, null, 2);
      else if (file === FIT_EXPORT) {
        const fitId = run.envelope.representation_fit?.representation_id;
        const fit = fitId ? bundle.fits[fitId] : undefined;
        text = fit === undefined ? undefined : JSON.stringify(fit, null, 1);
      } else text = run.exports[file];
      if (text === undefined) throw new ApiError(404, { code: "export_not_found", message: `${file} was not saved for run ${runId}.` });
      return new Blob([text], { type: file.endsWith(".json") ? "application/json" : "text/csv" });
    },
  };
}
