// Browser-owned experiment history (#76): IndexedDB holds every experiment this browser submitted or
// imported, and the complete result bundle of each finished one, so results stay readable, comparable
// and exportable after a reload with the backend gone. Small preferences stay in localStorage.
//
// Scope: this browser profile and this site (origin). Clearing site data, private windows, another
// browser or another address all mean a different, empty history. It is not an account or a sync.
import { ApiError, type ResultBundle } from "../api/types";
import { sha256Hex } from "./digest";

export type ExperimentMode = "live" | "fixture";

export interface StoredExperiment {
  comparison_id: string;
  mode: ExperimentMode;
  /** submitted here, migrated from the pre-#76 list, or imported from an export file. */
  origin: "submitted" | "migrated" | "imported";
  submitted_at: string;
  summary: [string, string][];
  run_count: number;
  diagnostic_id?: string;
  /** pending: not saved yet (running, or saving failed: see last_error). saved: the bundle is stored.
   *  unavailable: the server no longer has results to save (see unavailable_reason). */
  status: "pending" | "saved" | "unavailable";
  /** The submission's credential (#77); dropped once the receipt is confirmed. */
  job_token: string | null;
  /** Whether the server was told the bundle is safely stored. */
  receipt: "pending" | "confirmed" | "failed" | "not_applicable";
  last_error: string | null;
  unavailable_reason: string | null;
  bundle_sha256: string | null;
  saved_at: string | null;
  demonstration: boolean;
  provenance: Record<string, unknown> | null;
}

export class StorageError extends Error {
  constructor(readonly kind: "unavailable" | "quota" | "blocked" | "failed", message: string) {
    super(message);
  }
}

export class BundleError extends Error {}

const STORES = { experiments: "experiments", bundles: "bundles" } as const;
const VERSION = 1;
const RUN_ID = /^run-[0-9a-f]{32}$|^run-fixture-/;

function describe(error: unknown, action: string): StorageError {
  if (error instanceof StorageError) return error;
  const name = (error as DOMException | null)?.name;
  if (name === "QuotaExceededError") {
    return new StorageError("quota", `Browser storage is full, so ${action} failed. Free space by exporting and deleting older experiments, then retry.`);
  }
  const detail = error instanceof Error ? error.message : String(error ?? "unknown error");
  return new StorageError("failed", `${action} failed in browser storage (${name ?? "error"}: ${detail}).`);
}

function request<T>(r: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => { r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error); });
}

/** Resolves only when the transaction has committed; any error or abort rejects. */
function committed(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new DOMException("The transaction was aborted", "AbortError"));
  });
}

export function databaseName(mode: ExperimentMode): string {
  return mode === "live" ? "qcluster-lab" : "qcluster-lab-demonstration";   // demonstrations never mix with real runs
}

// ---- bundle validation -------------------------------------------------------------------------
const TERMINAL = new Set(["completed", "failed", "lost"]);

/** A bundle the app can rely on offline, or a BundleError naming what is wrong. */
export function validateBundle(value: unknown, comparisonId?: string): ResultBundle {
  const fail = (why: string): never => { throw new BundleError(`The result bundle is not valid: ${why}.`); };
  const b = value as ResultBundle;
  if (!b || typeof b !== "object") fail("it is not a JSON object");
  if (b.kind !== "qcluster_result_bundle") fail(`kind is ${JSON.stringify(b.kind)}`);
  if (b.bundle_version !== 1) fail(`bundle_version ${JSON.stringify(b.bundle_version)} is not supported (expected 1)`);
  if (typeof b.comparison_id !== "string" || !b.comparison_id) fail("comparison_id is missing");
  if (comparisonId && b.comparison_id !== comparisonId) fail(`it belongs to ${b.comparison_id}, not ${comparisonId}`);
  const diagnostics = b.diagnostics ?? [];
  if (!Array.isArray(b.runs) || !Array.isArray(diagnostics)) fail("runs or diagnostics is malformed");
  if (b.runs.length === 0 && diagnostics.length === 0) fail("it has no runs");
  if (!b.fits || typeof b.fits !== "object" || Array.isArray(b.fits)) fail("fits is missing");
  const ids = new Set<string>();
  for (const run of b.runs) {
    if (!run || typeof run.run_id !== "string" || !RUN_ID.test(run.run_id)) fail("a run has no valid run_id");
    if (ids.has(run.run_id)) fail(`run ${run.run_id} appears twice`);
    ids.add(run.run_id);
    if (!TERMINAL.has(run.state)) fail(`run ${run.run_id} is ${JSON.stringify(run.state)}, not finished`);
    if (run.envelope !== null) {
      if (typeof run.envelope !== "object" || run.envelope.run_id !== run.run_id || run.envelope.record?.run_id !== run.run_id) {
        fail(`run ${run.run_id} carries another run's record`);
      }
    }
    if (!run.exports || typeof run.exports !== "object" || Object.values(run.exports).some((t) => typeof t !== "string")) {
      fail(`run ${run.run_id} has malformed exports`);
    }
  }
  for (const d of diagnostics) {
    if (!d || typeof d.diagnostic_id !== "string" || !/^zne-/.test(d.diagnostic_id)) fail("a diagnostic has no valid ID");
    if (!TERMINAL.has(d.state)) fail(`diagnostic ${d.diagnostic_id} is ${JSON.stringify(d.state)}, not finished`);
    if (d.record !== null && (typeof d.record !== "object" || d.record.diagnostic_id !== d.diagnostic_id
                              || d.record.source_run_id !== d.source_run_id)) {
      fail(`diagnostic ${d.diagnostic_id} carries another diagnostic's record`);
    }
  }
  const complete = b.runs.every((r) => r.envelope !== null) && diagnostics.every((d) => d.record !== null);
  if (b.complete !== complete) fail("complete does not match the runs");
  return b;
}

/** Download → digest check → parse → validate: what may be stored. */
export async function checkDownloaded(text: string, sha256: string | null, comparisonId: string): Promise<{ bundle: ResultBundle; sha: string }> {
  const sha = await sha256Hex(text);
  if (!sha256) throw new BundleError("The server sent no X-Bundle-SHA256, so the download cannot be checked. Nothing was saved.");
  if (sha !== sha256) {
    throw new BundleError("The bundle download was incomplete or altered (its SHA-256 does not match the server's). Nothing was saved; it will be downloaded again.");
  }
  let parsed: unknown;
  try { parsed = JSON.parse(text); } catch { throw new BundleError("The bundle is not valid JSON. Nothing was saved."); }
  return { bundle: validateBundle(parsed, comparisonId), sha };
}

// ---- the store -----------------------------------------------------------------------------------
export interface ExportFileContent {
  kind: "qcluster_experiment_export";
  export_version: 1;
  exported_at: string;
  exported_from: string;
  experiment: Omit<StoredExperiment, "job_token" | "last_error" | "receipt">;
  bundle_sha256: string;
  bundle_text: string;
}

export type ImportResult = { status: "imported"; entry: StoredExperiment } | { status: "already_present"; entry: StoredExperiment };

export class ExperimentStore {
  private constructor(private readonly db: IDBDatabase, readonly mode: ExperimentMode) {}

  static async open(mode: ExperimentMode, factory: IDBFactory | null | undefined = globalThis.indexedDB): Promise<ExperimentStore> {
    if (!factory) throw new StorageError("unavailable", "This browser offers no IndexedDB, so results cannot be kept here.");
    let open: IDBOpenDBRequest;
    try {
      open = factory.open(databaseName(mode), VERSION);
    } catch (error) {
      throw new StorageError("unavailable", `Browser storage is unavailable (${error instanceof Error ? error.message : String(error)}). Private browsing or site settings may block it.`);
    }
    open.onupgradeneeded = () => {
      const db = open.result;
      if (!db.objectStoreNames.contains(STORES.experiments)) db.createObjectStore(STORES.experiments, { keyPath: "comparison_id" });
      if (!db.objectStoreNames.contains(STORES.bundles)) db.createObjectStore(STORES.bundles, { keyPath: "comparison_id" });
    };
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      open.onsuccess = () => resolve(open.result);
      open.onerror = () => reject(new StorageError("unavailable", `Browser storage could not be opened (${open.error?.name ?? "error"}). Private browsing or site settings may block it.`));
      open.onblocked = () => reject(new StorageError("blocked", "Browser storage is blocked by another open tab of this app. Close the other tabs and reload."));
    });
    return new ExperimentStore(db, mode);
  }

  close(): void { this.db.close(); }

  async list(): Promise<StoredExperiment[]> {
    const tx = this.db.transaction(STORES.experiments, "readonly");
    const all = await request(tx.objectStore(STORES.experiments).getAll() as IDBRequest<StoredExperiment[]>);
    return all.sort((a, b) => b.submitted_at.localeCompare(a.submitted_at));
  }

  async get(comparisonId: string): Promise<StoredExperiment | undefined> {
    const tx = this.db.transaction(STORES.experiments, "readonly");
    return request(tx.objectStore(STORES.experiments).get(comparisonId) as IDBRequest<StoredExperiment | undefined>);
  }

  async put(entry: StoredExperiment): Promise<void> {
    try {
      const tx = this.db.transaction(STORES.experiments, "readwrite");
      tx.objectStore(STORES.experiments).put(entry);
      await committed(tx);
    } catch (error) {
      throw describe(error, "Saving the experiment");
    }
  }

  async update(comparisonId: string, changes: Partial<StoredExperiment>): Promise<StoredExperiment> {
    const current = await this.get(comparisonId);
    if (!current) throw new StorageError("failed", `Experiment ${comparisonId} is no longer stored in this browser.`);
    const next = { ...current, ...changes };
    await this.put(next);
    return next;
  }

  /** The bundle and its experiment, written in ONE transaction: both are stored, or neither is. */
  async saveBundle(comparisonId: string, text: string, sha: string, changes: Partial<StoredExperiment> = {}): Promise<StoredExperiment> {
    try {
      const tx = this.db.transaction([STORES.experiments, STORES.bundles], "readwrite");
      const done = committed(tx);
      const experiments = tx.objectStore(STORES.experiments);
      const current = await request(experiments.get(comparisonId) as IDBRequest<StoredExperiment | undefined>);
      if (!current) {
        tx.abort();
        await done.catch(() => undefined);
        throw new StorageError("failed", `Experiment ${comparisonId} was deleted from this browser before its results arrived.`);
      }
      const next: StoredExperiment = { ...current, ...changes, status: "saved", bundle_sha256: sha, saved_at: new Date().toISOString(),
                                       last_error: null, unavailable_reason: null };
      tx.objectStore(STORES.bundles).put({ comparison_id: comparisonId, sha256: sha, text });
      experiments.put(next);
      await done;                                       // only now is the save durable
      return next;
    } catch (error) {
      throw describe(error, "Saving the results");
    }
  }

  /** The stored bundle, checked against its digest again (a corrupted copy is reported, never shown). */
  async bundle(comparisonId: string): Promise<ResultBundle | null> {
    const tx = this.db.transaction(STORES.bundles, "readonly");
    const row = await request(tx.objectStore(STORES.bundles).get(comparisonId) as IDBRequest<{ text: string; sha256: string } | undefined>);
    if (!row) return null;
    if (await sha256Hex(row.text) !== row.sha256) throw new BundleError("The copy stored in this browser is damaged (its digest changed).");
    return validateBundle(JSON.parse(row.text), comparisonId);
  }

  /** #83: a saved bundle that holds this run's record, to send when the server no longer has the run. */
  async bundleWithRun(runId: string): Promise<{ text: string; sha256: string } | null> {
    const tx = this.db.transaction(STORES.bundles, "readonly");
    const rows = await request(tx.objectStore(STORES.bundles).getAll() as IDBRequest<{ text: string; sha256: string }[]>);
    for (const row of rows) {
      if (!row.text.includes(runId)) continue;
      try {
        const bundle = JSON.parse(row.text) as ResultBundle;
        if (bundle.runs?.some((r) => r.run_id === runId && r.envelope)) return { text: row.text, sha256: row.sha256 };
      } catch { /* a damaged copy is not a source */ }
    }
    return null;
  }

  /** Explicit deletion: the experiment and its bundle, together. */
  async remove(comparisonId: string): Promise<void> {
    try {
      const tx = this.db.transaction([STORES.experiments, STORES.bundles], "readwrite");
      tx.objectStore(STORES.experiments).delete(comparisonId);
      tx.objectStore(STORES.bundles).delete(comparisonId);
      await committed(tx);
    } catch (error) {
      throw describe(error, "Deleting the experiment");
    }
  }

  /** A self-contained file: the experiment (without its credential) and the exact bundle bytes. */
  async exportExperiment(comparisonId: string): Promise<string> {
    const entry = await this.get(comparisonId);
    const tx = this.db.transaction(STORES.bundles, "readonly");
    const row = await request(tx.objectStore(STORES.bundles).get(comparisonId) as IDBRequest<{ text: string; sha256: string } | undefined>);
    if (!entry || !row) throw new StorageError("failed", "Only experiments whose results are saved in this browser can be exported.");
    const { job_token: _token, last_error: _error, receipt: _receipt, ...experiment } = entry;
    const file: ExportFileContent = { kind: "qcluster_experiment_export", export_version: 1, exported_at: new Date().toISOString(),
                                      exported_from: globalThis.location?.origin ?? "unknown", experiment,
                                      bundle_sha256: row.sha256, bundle_text: row.text };
    return JSON.stringify(file, null, 1);
  }

  /** Validated import. Never overwrites a different experiment; the same one again is a no-op. */
  async importExperiment(text: string, fileName: string): Promise<ImportResult> {
    let file: ExportFileContent;
    try { file = JSON.parse(text); } catch { throw new BundleError(`${fileName} is not a QCluster Lab export (not JSON).`); }
    if (file?.kind !== "qcluster_experiment_export" || file.export_version !== 1) {
      throw new BundleError(`${fileName} is not a QCluster Lab experiment export (version 1).`);
    }
    const experiment = file.experiment;
    if (!experiment || typeof experiment.comparison_id !== "string") throw new BundleError(`${fileName} names no experiment.`);
    if (experiment.mode !== this.mode) {
      throw new BundleError(experiment.mode === "fixture"
        ? `${fileName} holds demonstration (fixture) results; import it in fixture mode, never among real runs.`
        : `${fileName} holds live results; import it in live mode.`);
    }
    if (typeof file.bundle_text !== "string" || await sha256Hex(file.bundle_text) !== file.bundle_sha256) {
      throw new BundleError(`${fileName} is damaged: its results do not match their recorded SHA-256.`);
    }
    validateBundle(JSON.parse(file.bundle_text), experiment.comparison_id);
    const existing = await this.get(experiment.comparison_id);
    if (existing) {
      if (existing.bundle_sha256 === file.bundle_sha256) return { status: "already_present", entry: existing };
      throw new BundleError(`A different experiment ${experiment.comparison_id} is already stored here. Nothing was replaced; delete it first to import this file.`);
    }
    const entry: StoredExperiment = {
      ...experiment, origin: "imported", status: "saved", job_token: null, receipt: "not_applicable", last_error: null,
      unavailable_reason: null, bundle_sha256: file.bundle_sha256, saved_at: new Date().toISOString(),
      provenance: { ...(experiment.provenance ?? {}), imported_at: new Date().toISOString(), file_name: fileName,
                    exported_at: file.exported_at, exported_from: file.exported_from, original_origin: experiment.origin },
    };
    try {
      // One transaction: the entry and its bundle together. add() never overwrites (a race is a ConstraintError).
      const tx = this.db.transaction([STORES.experiments, STORES.bundles], "readwrite");
      tx.objectStore(STORES.experiments).add(entry);
      tx.objectStore(STORES.bundles).add({ comparison_id: entry.comparison_id, sha256: file.bundle_sha256, text: file.bundle_text });
      await committed(tx);
    } catch (error) {
      if ((error as DOMException | null)?.name === "ConstraintError") {
        throw new BundleError(`Experiment ${entry.comparison_id} is already stored here. Nothing was replaced.`);
      }
      throw describe(error, "Importing the experiment");
    }
    return { status: "imported", entry };
  }
}

/** A failed request's message, with the server's removal reason when there is one. */
export function removalReason(error: unknown): string | null {
  if (!(error instanceof ApiError)) return null;
  if (error.status === 410) {
    const reason = error.body.details?.reason;
    return reason === "received"
      ? "the server removed its copy after this browser confirmed saving it"
      : reason === "expired"
        ? "the server's retention period ended before this browser saved the results"
        : error.body.message;
  }
  if (error.status === 404) return "the server has no record of this experiment (another server, or its data was reset)";
  return null;
}
