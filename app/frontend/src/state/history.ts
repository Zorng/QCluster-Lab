// The pre-#76 experiment list (localStorage). Browser-owned history now lives in IndexedDB
// (src/storage/experiments.ts); this only reads the old list once, to migrate it.

export interface ExperimentEntry {
  comparison_id: string;
  submitted_at: string;
  mode: "fixture" | "live";
  /** The compact summary at submission time: [label, value] pairs. */
  summary: [string, string][];
  run_count: number;
}

const KEY = "qcluster.experiments.v1";

function valid(entry: unknown): entry is ExperimentEntry {
  const e = entry as ExperimentEntry;
  return !!e && typeof e.comparison_id === "string" && typeof e.submitted_at === "string"
    && (e.mode === "fixture" || e.mode === "live") && Array.isArray(e.summary) && typeof e.run_count === "number";
}

export function loadExperiments(storage: Pick<Storage, "getItem"> | undefined = globalThis.localStorage): ExperimentEntry[] {
  try {
    const raw = JSON.parse(storage?.getItem(KEY) ?? "[]");
    return Array.isArray(raw) ? raw.filter(valid) : [];
  } catch {
    return [];                                     // corrupted storage: start empty, never crash
  }
}
