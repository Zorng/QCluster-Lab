// Experiments submitted from this browser, newest first. The API groups runs into comparisons but its
// run list does not carry the comparison, so the app remembers what it submitted (backend unchanged).
// Kept in localStorage; the runs themselves stay on the server.

export interface ExperimentEntry {
  comparison_id: string;
  submitted_at: string;
  mode: "fixture" | "live";
  /** The compact summary at submission time: [label, value] pairs. */
  summary: [string, string][];
  run_count: number;
}

const KEY = "qcluster.experiments.v1";
const MAX = 50;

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

export function rememberExperiment(entry: ExperimentEntry,
  storage: Pick<Storage, "getItem" | "setItem"> | undefined = globalThis.localStorage): ExperimentEntry[] {
  const next = [entry, ...loadExperiments(storage).filter((e) => e.comparison_id !== entry.comparison_id)].slice(0, MAX);
  try { storage?.setItem(KEY, JSON.stringify(next)); } catch { /* private mode or quota: keep in memory */ }
  return next;
}
