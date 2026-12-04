// Experiment history: experiments submitted from this browser (each a group of runs), every run the
// server has saved, and the saved studies. Results open grouped by experiment, comparison first.
import { useRef, useState, type ReactNode } from "react";
import { ArrowLeft, ChevronRight, Download, Trash2, Upload } from "lucide-react";
import type { ApiClient, StudyKind } from "../api/types";
import { Section } from "../components/common";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import type { StoredExperiment } from "../storage/experiments";
import { ResultsScreen } from "./ResultsScreen";
import { storageLine, type StoredResultsOptions } from "./StoredResults";
import { RunsScreen } from "./RunsScreen";
import { StudiesScreen, StudyDetailScreen } from "./StudiesScreen";

export type HistoryView =
  | { kind: "list"; tab: "experiments" | "runs" | "studies" }
  | { kind: "experiment"; comparisonId: string }
  | { kind: "runs"; runIds: string[]; sourceOf?: string; savedComparisonId?: string }
  | { kind: "study"; studyKind: StudyKind; id: string };

function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}

export interface HistoryActions {
  onExport: (comparisonId: string) => Promise<void>;
  onDelete: (comparisonId: string) => Promise<void>;
  onImport: (file: File) => Promise<string>;
}

const TONE = { ok: "text-success", busy: "text-muted-foreground", warn: "text-warning", error: "text-destructive" } as const;

export function HistoryScreen({ api, experiments, storageError, view, onView, pollIntervalMs, onNewExperiment, renderExperiment, actions }: {
  api: ApiClient; experiments: StoredExperiment[]; storageError: string | null; view: HistoryView; onView: (view: HistoryView) => void;
  pollIntervalMs: number; onNewExperiment: () => void;
  renderExperiment: (comparisonId: string, options?: StoredResultsOptions) => ReactNode; actions: HistoryActions;
}) {
  const [confirming, setConfirming] = useState<string | null>(null);
  const [message, setMessage] = useState<{ tone: "ok" | "error"; text: string } | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const act = async (work: () => Promise<string | void>, done?: string) => {
    try {
      const text = await work();
      setMessage(text || done ? { tone: "ok", text: (text || done)! } : null);
    } catch (error) {
      setMessage({ tone: "error", text: error instanceof Error ? error.message : String(error) });
    }
  };
  const back = (to: "experiments" | "runs" | "studies", label: string) => (
    <Button variant="ghost" size="sm" className="press -ml-2 text-muted-foreground" onClick={() => onView({ kind: "list", tab: to })}>
      <ArrowLeft className="size-4" aria-hidden="true" />{label}
    </Button>
  );

  if (view.kind === "experiment") {
    const entry = experiments.find((e) => e.comparison_id === view.comparisonId);
    return (
      <div className="space-y-4">
        {back("experiments", "Back to experiment history")}
        {entry && (
          <section aria-labelledby="history-exp-title" className="rounded-xl border bg-card p-4 text-sm shadow-xs">
            <h2 id="history-exp-title" className="font-semibold">Experiment of {when(entry.submitted_at)}</h2>
            <dl className="mt-2 grid gap-x-4 gap-y-1 sm:grid-cols-[auto_1fr]">
              {entry.summary.map(([label, value]) => (
                <div key={label} className="contents"><dt className="text-muted-foreground">{label}</dt><dd>{value}</dd></div>
              ))}
              {entry.provenance && (
                <div className="contents"><dt className="text-muted-foreground">Imported</dt>
                  <dd>from {String(entry.provenance.file_name)}, exported {when(String(entry.provenance.exported_at))} at {String(entry.provenance.exported_from)}</dd></div>
              )}
            </dl>
          </section>
        )}
        {renderExperiment(view.comparisonId)}
      </div>
    );
  }
  if (view.kind === "runs") {
    const onOpen = (runIds: string[]) => onView({ kind: "runs", runIds });
    const sourceOf = view.sourceOf;
    const onBack = () => onView(sourceOf ? { kind: "experiment", comparisonId: sourceOf } : { kind: "list", tab: "runs" });
    if (view.savedComparisonId) return renderExperiment(view.savedComparisonId, { source: { runIds: view.runIds, onOpen, onBack } });
    return <ResultsScreen api={api} runIds={view.runIds} onOpen={onOpen}
      backLabel={sourceOf ? "Back to ZNE diagnostic" : "Back to all runs"} onBack={onBack} />;
  }
  if (view.kind === "study") {
    return <StudyDetailScreen api={api} kind={view.studyKind} studyId={view.id} onBack={() => onView({ kind: "list", tab: "studies" })} />;
  }

  return (
    <Tabs value={view.tab} onValueChange={(tab) => onView({ kind: "list", tab: tab as typeof view.tab })} className="space-y-4">
      <TabsList>
        <TabsTrigger value="experiments">Experiments</TabsTrigger>
        <TabsTrigger value="runs">All saved runs</TabsTrigger>
        <TabsTrigger value="studies">Saved studies</TabsTrigger>
      </TabsList>
      <TabsContent value="experiments">
        <Section title="Experiments" id="experiments-title"
          description={api.mode === "live"
            ? "Kept in this browser: each experiment and, once its runs finish, its complete results."
            : "Demonstration experiments (fixture replays), kept apart from real runs in this browser."}
          actions={
            <>
              <input ref={fileInput} type="file" accept="application/json,.json" className="sr-only" tabIndex={-1} aria-label="Experiment file to import"
                onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void act(() => actions.onImport(file)); }} />
              <Button variant="outline" size="sm" className="press" onClick={() => fileInput.current?.click()} disabled={!!storageError}>
                <Upload className="size-4" aria-hidden="true" />Import
              </Button>
            </>
          }>
          <p className="mb-3 text-sm text-muted-foreground">
            Stored in this browser only, for this site. Clearing site data, a private window, another browser or another
            address means a different, empty history: export what you want to keep.
          </p>
          {storageError && <p role="alert" className="reason mb-3 text-sm text-destructive">Browser storage is unavailable: {storageError}</p>}
          {message && <p role={message.tone === "error" ? "alert" : "status"} className={cn("reason mb-3 text-sm", message.tone === "error" ? "text-destructive" : "text-success")}>{message.text}</p>}
          {experiments.length === 0 ? (
            <div className="flex flex-col items-center gap-3 rounded-lg border border-dashed py-10 text-center">
              <p className="text-sm text-muted-foreground">No experiments in this browser yet. Every run the server still holds is under All saved runs.</p>
              <Button className="press" onClick={onNewExperiment}>Set up an experiment</Button>
            </div>
          ) : (
            <ul className="divide-y" aria-label="Experiments">
              {experiments.map((entry) => {
                const line = storageLine(entry, null);
                return (
                  <li key={entry.comparison_id} className="flex flex-wrap items-center gap-2 py-1">
                    <button type="button" onClick={() => onView({ kind: "experiment", comparisonId: entry.comparison_id })}
                      className="press flex min-w-0 flex-1 items-center gap-3 rounded-md px-2 py-2 text-left hover:bg-muted/60">
                      <span className="min-w-0 flex-1">
                        <span className="block font-medium">
                          {when(entry.submitted_at)} · {entry.diagnostic_id ? "ZNE diagnostic" : `${entry.run_count} run${entry.run_count === 1 ? "" : "s"}`}
                          {entry.demonstration && <span className="ml-2 rounded-full bg-accent px-2 py-0.5 text-xs font-normal text-accent-foreground">demonstration</span>}
                          {entry.origin === "imported" && <span className="ml-2 rounded-full bg-secondary px-2 py-0.5 text-xs font-normal">imported</span>}
                        </span>
                        <span className="block truncate text-sm text-muted-foreground">
                          {entry.summary.filter(([label]) => label !== "Runs").map(([, value]) => value).join(" · ")}
                        </span>
                        {line && <span className={cn("reason clamp-2 block text-xs", TONE[line.tone])}>{line.text}</span>}
                      </span>
                      <ChevronRight className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                    </button>
                    {entry.status === "saved" && (
                      <Button variant="ghost" size="sm" className="press" onClick={() => void act(() => actions.onExport(entry.comparison_id))}>
                        <Download className="size-4" aria-hidden="true" />Export<span className="sr-only"> experiment of {when(entry.submitted_at)}</span>
                      </Button>
                    )}
                    {confirming === entry.comparison_id ? (
                      <span className="flex items-center gap-1">
                        <Button variant="destructive" size="sm" className="press"
                          onClick={() => { setConfirming(null); void act(() => actions.onDelete(entry.comparison_id), "Deleted from this browser."); }}>
                          Delete permanently
                        </Button>
                        <Button variant="ghost" size="sm" className="press" onClick={() => setConfirming(null)}>Keep</Button>
                      </span>
                    ) : (
                      <Button variant="ghost" size="sm" className="press text-muted-foreground" onClick={() => setConfirming(entry.comparison_id)}>
                        <Trash2 className="size-4" aria-hidden="true" />Delete<span className="sr-only"> experiment of {when(entry.submitted_at)}</span>
                      </Button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </Section>
      </TabsContent>
      <TabsContent value="runs">
        <RunsScreen api={api} comparisonId={null} pollIntervalMs={pollIntervalMs} onOpen={(runIds) => onView({ kind: "runs", runIds })}
          onNewExperiment={onNewExperiment} />
      </TabsContent>
      <TabsContent value="studies">
        <StudiesScreen api={api} onOpen={(studyKind, id) => onView({ kind: "study", studyKind, id })} />
      </TabsContent>
    </Tabs>
  );
}
