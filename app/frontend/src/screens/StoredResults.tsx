// One experiment's results, from this browser when they are saved there (#76), otherwise from the server
// while it still has them, with a line that says which, and what is still missing.
import { useEffect, useMemo, useState } from "react";
import { CircleAlert, CircleCheck, HardDrive, Loader, RotateCw } from "lucide-react";
import type { ApiClient, ResultBundle } from "../api/types";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { describeError } from "../state/format";
import type { Loadable } from "../state/loadable";
import type { ExperimentStore, StoredExperiment } from "../storage/experiments";
import { bundleClient } from "../storage/sync";
import { ExperimentResults } from "./Pipeline";
import { ResultsScreen } from "./ResultsScreen";
import { DiagnosticProgress } from "./Zne";

export function storageLine(entry: StoredExperiment | undefined, storageError: string | null): { tone: "ok" | "busy" | "warn" | "error"; text: string } | null {
  if (storageError) return { tone: "error", text: `Not saved in this browser: ${storageError}` };
  if (!entry) return null;
  const demo = entry.demonstration ? " (demonstration: replayed example records)" : "";
  if (entry.status === "unavailable") {
    return { tone: "error", text: `Results unavailable: ${entry.unavailable_reason}. Nothing from this experiment is saved in this browser.` };
  }
  if (entry.status === "pending") {
    return entry.last_error
      ? { tone: "error", text: `Not saved in this browser yet: ${entry.last_error}` }
      : { tone: "busy", text: `The results will be saved in this browser when every run has finished${demo}.` };
  }
  if (entry.receipt === "failed") return { tone: "warn", text: entry.last_error ?? "Saved in this browser; the server was not told yet." };
  if (entry.receipt === "pending") return { tone: "busy", text: `Saved in this browser${demo}; telling the server it may remove its copy…` };
  const how = entry.origin === "imported" ? ` (imported from ${String(entry.provenance?.file_name ?? "a file")})`
    : entry.receipt === "confirmed" ? "; the server was told it may remove its copy" : "";
  return { tone: "ok", text: `Saved in this browser${how}${demo}. Readable without the server.` };
}

export function StorageLine({ entry, storageError, onRetry }: { entry: StoredExperiment | undefined; storageError: string | null; onRetry?: () => void }) {
  const line = storageLine(entry, storageError);
  if (!line) return null;
  const Icon = line.tone === "ok" ? CircleCheck : line.tone === "busy" ? Loader : CircleAlert;
  const retry = onRetry && entry && (entry.last_error || entry.receipt === "failed");
  return (
    <div role="status" className={cn("flex flex-wrap items-center gap-2 rounded-lg border px-3 py-2 text-sm",
      line.tone === "ok" && "border-success/30 bg-success/10",
      line.tone === "busy" && "bg-muted/50",
      line.tone === "warn" && "border-warning/40 bg-warning/10",
      line.tone === "error" && "border-destructive/30 bg-destructive/5 text-destructive")}>
      <HardDrive className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
      <Icon className={cn("size-4 shrink-0", line.tone === "busy" && "animate-spin motion-reduce:animate-none")} aria-hidden="true" />
      <span className="reason min-w-0 flex-1">{line.text}</span>
      {retry && (
        <Button variant="outline" size="sm" className="press" onClick={onRetry}><RotateCw className="size-3.5" aria-hidden="true" />Retry</Button>
      )}
    </div>
  );
}

export interface StoredResultsOptions {
  changedSince?: boolean;
  onEdit?: () => void;
  diagnosticId?: string;
  source?: { runIds: string[]; onBack: () => void; onOpen: (runIds: string[]) => void };
}

export function StoredResults({ api, store, entry, comparisonId, storageError, pollIntervalMs, changedSince, onEdit, onRetry,
                                diagnosticId, source, onExport }: StoredResultsOptions & {
  api: ApiClient; store: ExperimentStore | null; entry: StoredExperiment | undefined; comparisonId: string; storageError: string | null;
  pollIntervalMs: number; onRetry?: () => void; onExport?: () => Promise<void>;
}) {
  const saved = entry?.status === "saved" && store !== null;
  const [bundle, setBundle] = useState<Loadable<ResultBundle> | null>(null);
  useEffect(() => {
    if (!saved || !store) { setBundle(null); return; }
    let cancelled = false;
    setBundle({ status: "loading" });
    store.bundle(comparisonId).then(
      (data) => !cancelled && setBundle(data ? { status: "ready", data } : { status: "error", message: "The saved copy is missing." }),
      (error) => !cancelled && setBundle({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [saved, store, comparisonId, entry?.bundle_sha256]);
  const savedBundle = bundle?.status === "ready" && bundle.data.comparison_id === comparisonId ? bundle.data : null;
  const client = useMemo(() => (savedBundle ? bundleClient(savedBundle, api) : api), [savedBundle, api]);
  const diagnostic = savedBundle ? savedBundle.diagnostics?.[0]?.diagnostic_id : diagnosticId ?? entry?.diagnostic_id;

  return (
    <div className="space-y-4">
      <StorageLine entry={entry} storageError={storageError} onRetry={onRetry} />
      {bundle?.status === "error" && (
        <p role="alert" className="reason text-sm text-destructive">The copy saved in this browser cannot be read: {bundle.message}</p>
      )}
      {entry?.status !== "unavailable" && (source ? (
        <ResultsScreen api={client} runIds={source.runIds} onOpen={source.onOpen}
          onBack={source.onBack} backLabel="Back to ZNE diagnostic" />
      ) : diagnostic ? (
        <DiagnosticProgress key={diagnostic} api={client} diagnosticId={diagnostic} pollMs={pollIntervalMs}
          exportBundle={savedBundle ? onExport : undefined} />
      ) : (
        <ExperimentResults api={client} comparisonId={comparisonId} pollIntervalMs={pollIntervalMs} changedSince={changedSince} onEdit={onEdit} />
      ))}
    </div>
  );
}
