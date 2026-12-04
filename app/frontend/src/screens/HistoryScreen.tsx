// Experiment history: experiments submitted from this browser (each a group of runs), every run the
// server has saved, and the saved studies. Results open grouped by experiment, comparison first.
import { ArrowLeft, ChevronRight } from "lucide-react";
import type { ApiClient, StudyKind } from "../api/types";
import { Section } from "../components/common";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { ExperimentEntry } from "../state/history";
import { ExperimentResults } from "./Pipeline";
import { ResultsScreen } from "./ResultsScreen";
import { RunsScreen } from "./RunsScreen";
import { StudiesScreen, StudyDetailScreen } from "./StudiesScreen";

export type HistoryView =
  | { kind: "list"; tab: "experiments" | "runs" | "studies" }
  | { kind: "experiment"; entry: ExperimentEntry }
  | { kind: "runs"; runIds: string[] }
  | { kind: "study"; studyKind: StudyKind; id: string };

function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}

export function HistoryScreen({ api, experiments, view, onView, pollIntervalMs, onNewExperiment }: {
  api: ApiClient; experiments: ExperimentEntry[]; view: HistoryView; onView: (view: HistoryView) => void;
  pollIntervalMs: number; onNewExperiment: () => void;
}) {
  const back = (to: "experiments" | "runs" | "studies", label: string) => (
    <Button variant="ghost" size="sm" className="press -ml-2 text-muted-foreground" onClick={() => onView({ kind: "list", tab: to })}>
      <ArrowLeft className="size-4" aria-hidden="true" />{label}
    </Button>
  );

  if (view.kind === "experiment") {
    return (
      <div className="space-y-4">
        {back("experiments", "Back to experiment history")}
        <section aria-labelledby="history-exp-title" className="rounded-xl border bg-card p-4 text-sm shadow-xs">
          <h2 id="history-exp-title" className="font-semibold">Experiment of {when(view.entry.submitted_at)}</h2>
          <dl className="mt-2 grid gap-x-4 gap-y-1 sm:grid-cols-[auto_1fr]">
            {view.entry.summary.map(([label, value]) => (
              <div key={label} className="contents"><dt className="text-muted-foreground">{label}</dt><dd>{value}</dd></div>
            ))}
          </dl>
        </section>
        <ExperimentResults api={api} comparisonId={view.entry.comparison_id} pollIntervalMs={pollIntervalMs} />
      </div>
    );
  }
  if (view.kind === "runs") {
    return <ResultsScreen api={api} runIds={view.runIds} onOpen={(runIds) => onView({ kind: "runs", runIds })}
      backLabel="Back to all runs" onBack={() => onView({ kind: "list", tab: "runs" })} />;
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
            ? "Experiments submitted from this browser, newest first. Each groups the runs it queued."
            : "Experiments submitted in this session (fixture replays are not kept after a reload)."}>
          {experiments.length === 0 ? (
            <div className="flex flex-col items-center gap-3 rounded-lg border border-dashed py-10 text-center">
              <p className="text-sm text-muted-foreground">No experiments yet. Every run the server saved is under All saved runs.</p>
              <Button className="press" onClick={onNewExperiment}>Set up an experiment</Button>
            </div>
          ) : (
            <ul className="divide-y" aria-label="Experiments">
              {experiments.map((entry) => (
                <li key={entry.comparison_id}>
                  <button type="button" onClick={() => onView({ kind: "experiment", entry })}
                    className="press flex w-full items-center gap-3 rounded-md px-2 py-3 text-left hover:bg-muted/60">
                    <span className="min-w-0 flex-1">
                      <span className="block font-medium">{when(entry.submitted_at)} · {entry.run_count} run{entry.run_count === 1 ? "" : "s"}</span>
                      <span className="block truncate text-sm text-muted-foreground">
                        {entry.summary.filter(([label]) => label !== "Runs").map(([, value]) => value).join(" · ")}
                      </span>
                    </span>
                    <ChevronRight className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                  </button>
                </li>
              ))}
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
