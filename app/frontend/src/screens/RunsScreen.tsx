import { useCallback, useEffect, useState } from "react";
import { ApiError, type ApiClient, type RunStatus, type RunSummaryRow } from "../api/types";
import { CounterValue, MetricValue, Section, StatusBadge } from "../components/common";
import { Button } from "@/components/ui/button";
import { METHOD_LABELS, describeError, formatSeconds, humanReason, shortId } from "../state/format";
import { NOISE_LABELS, OPTIMIZER_LABELS } from "../state/form";
import type { Loadable } from "../state/loadable";
import { usePolling } from "../state/usePolling";

const FINISHED = new Set(["completed", "failed", "lost"]);
const PAGE = 50;
const th = "px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-muted-foreground";
const td = "px-3 py-2.5 align-top";
const tableClass = "stack-sm w-full text-sm [&_tbody_tr]:border-t [&_tbody_tr:hover]:bg-muted/40";
const muted = "text-sm text-muted-foreground";   // saved runs shown at a time; the live API pages with ?limit=&cursor= (#26)

interface Props {
  api: ApiClient;
  comparisonId: string | null;
  pollIntervalMs: number;
  onOpen: (runIds: string[]) => void;
  /** Where the empty state sends the user. */
  onNewExperiment?: () => void;
  /** Called once every run has finished, with the runs that saved a record (the experiment's results). */
  onFinished?: (runIds: string[]) => void;
  /** The list of every saved run below the experiment (default on). */
  showSaved?: boolean;
  title?: string;
}

export function RunsScreen({ api, comparisonId, pollIntervalMs, onOpen, onNewExperiment, onFinished, showSaved = true, title }: Props) {
  const [statuses, setStatuses] = useState<RunStatus[] | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [saved, setSaved] = useState<Loadable<RunSummaryRow[]>>({ status: "loading" });
  const [shown, setShown] = useState(PAGE);
  const [reload, setReload] = useState(0);
  const allFinished = statuses !== null && statuses.every((s) => FINISHED.has(s.state));
  // Lost runs, and runs that ended with an error before the package wrote a record, have nothing to open.
  const hasRecord = (s: RunStatus) => s.state !== "lost" && !s.error;
  const comparable = (statuses ?? []).filter(hasRecord);

  const poll = useCallback(async () => {
    if (!comparisonId) return true;
    try {
      const comparison = await api.getComparison(comparisonId);
      setStatuses(comparison.runs);
      setPollError(null);
      return comparison.runs.every((s) => FINISHED.has(s.state));
    } catch (error) {
      // A 4xx (for example an unknown comparison) will not change by retrying: stop polling.
      const permanent = error instanceof ApiError && error.status < 500;
      setPollError(`${describeError(error)}${permanent ? " Stopped checking." : " Retrying."}`);
      return permanent;
    }
  }, [api, comparisonId]);

  usePolling(poll, pollIntervalMs, comparisonId !== null && !allFinished);

  const finishedKey = allFinished ? comparable.map((s) => s.run_id).join(",") : null;
  useEffect(() => {
    if (finishedKey !== null) onFinished?.(finishedKey ? finishedKey.split(",") : []);
  }, [finishedKey, onFinished]);

  useEffect(() => {
    if (!showSaved) return;
    let cancelled = false;
    setSaved({ status: "loading" });
    api.listRuns().then(
      (rows) => !cancelled && setSaved({ status: "ready", data: rows }),
      (error) => !cancelled && setSaved({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, allFinished, reload, showSaved]);

  return (
    <>
      {comparisonId && (
        <Section title={title ?? `Comparison ${comparisonId}`} id="current-title"
          description={<>{statuses ? `${statuses.filter((x) => FINISHED.has(x.state)).length} of ${statuses.length} runs finished` : "Checking…"}
            {title && <> · <code className="font-mono text-xs" title="Comparison ID">{comparisonId}</code></>}</>}>
          {api.mode === "fixture" && (
            <p className={`${muted} mb-3`}>
              Fixture mode: these are saved example records, not runs of your settings. Each results page
              shows the settings the record was really produced with.
            </p>
          )}
          <div aria-live="polite">
            {statuses === null && <p role="status" className={muted}>Submitting…</p>}
            {pollError && <p role="alert" className="reason text-sm text-destructive">Status check failed: {pollError}</p>}
            {statuses?.length === 0 && (
              <p role="alert" className="text-sm text-destructive">This comparison has no runs: nothing was queued. Check the experiment settings and submit again.</p>
            )}
            {statuses && statuses.length > 0 && (
              <table className={tableClass}>
                <thead>
                  <tr><th scope="col" className={th}>Method</th><th scope="col" className={th}>Run</th><th scope="col" className={th}>Status</th><th scope="col" className={th}>Stage</th><th scope="col" className={th}><span className="sr-only">Open</span></th></tr>
                </thead>
                <tbody>
                  {statuses.map((s) => (
                    <tr key={s.run_id}>
                      <td data-label="Method" className={`${td} font-medium`}>
                        {METHOD_LABELS[s.method] ?? humanReason(s.method)}
                        {s.optimizer && <span className="ml-2 rounded-full bg-secondary px-2 py-0.5 text-xs font-normal text-secondary-foreground">{OPTIMIZER_LABELS[s.optimizer] ?? s.optimizer}</span>}
                        {s.noise && <span className="ml-2 rounded-full bg-muted px-2 py-0.5 text-xs font-normal text-muted-foreground">{NOISE_LABELS[s.noise]}</span>}
                        {s.representation && <span className="ml-2 rounded-full bg-accent px-2 py-0.5 text-xs font-normal text-accent-foreground">{s.representation === "classical" ? "classical PCA" : "quantum-assisted PCA"}</span>}
                      </td>
                      <td data-label="Run" className={td}><code className="font-mono text-xs text-muted-foreground" title={s.run_id}>{shortId(s.run_id)}</code></td>
                      <td data-label="Status" className={td}><StatusBadge state={s.state} /></td>
                      <td data-label="Stage" className={`${td} reason ${s.error ? "text-destructive" : "text-muted-foreground"}`}>
                        {s.error ? <>No record saved: {s.error}</> : s.stage ? humanReason(s.stage) : "—"}
                      </td>
                      <td className={`${td} text-right`}>
                        <Button variant="outline" size="sm" className="press" disabled={!FINISHED.has(s.state) || !hasRecord(s)} onClick={() => onOpen([s.run_id])}>
                          View<span className="sr-only"> {METHOD_LABELS[s.method] ?? s.method}{s.optimizer ? ` ${OPTIMIZER_LABELS[s.optimizer] ?? s.optimizer}` : ""}{s.noise ? ` ${NOISE_LABELS[s.noise]}` : ""} run</span>
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {!onFinished && allFinished && statuses!.length > 0 && comparable.length > 1 && (
              <div className="mt-4 flex justify-end">
                <Button className="press" onClick={() => onOpen(comparable.map((s) => s.run_id))}>Compare these {comparable.length} runs</Button>
              </div>
            )}
            {allFinished && comparable.length < statuses!.length && (
              <p className={`${muted} mt-2`}>Lost runs, and runs that stopped before saving a record, are left out of the comparison.</p>
            )}
          </div>
        </Section>
      )}

      {showSaved && <Section title="Saved runs" id="saved-title">
        {saved.status === "loading" && <p role="status" className={muted}>Loading saved runs…</p>}
        {saved.status === "error" && (
          <div role="alert" className="space-y-3">
            <p className="reason text-sm text-destructive">Could not load saved runs: {saved.message}</p>
            <Button variant="outline" onClick={() => setReload((n) => n + 1)}>Try again</Button>
          </div>
        )}
        {saved.status === "ready" && saved.data.length === 0 && (
          <div className="flex flex-col items-center gap-3 rounded-lg border border-dashed py-10 text-center">
            <p className={muted}>No runs yet. Run an experiment to see results here.</p>
            {onNewExperiment && <Button className="press" onClick={onNewExperiment}>Set up an experiment</Button>}
          </div>
        )}
        {saved.status === "ready" && saved.data.length > 0 && (
          <>
            <p className={`${muted} mb-3`}>
              Showing {Math.min(shown, saved.data.length).toLocaleString("en-US")} of {saved.data.length.toLocaleString("en-US")} runs, newest first.
            </p>
            <div className="overflow-x-auto">
            <table className={tableClass}>
              <thead>
                <tr>
                  <th scope="col" className={th}>Run</th><th scope="col" className={th}>Status</th><th scope="col" className={th}>Silhouette</th><th scope="col" className={th}>ARI</th>
                  <th scope="col" className={th}>Time</th><th scope="col" className={th}>Shots</th><th scope="col" className={th}><span className="sr-only">Open</span></th>
                </tr>
              </thead>
              <tbody>
                {saved.data.slice(0, shown).map((row) => (
                  <tr key={row.run_id}>
                    <td data-label="Run" className={td}>
                      <span className="font-medium">{METHOD_LABELS[row.method] ?? humanReason(row.method)}</span>{" "}
                      <code className="font-mono text-xs text-muted-foreground" title={row.run_id}>{shortId(row.run_id)}</code>{" "}
                      <span className="text-xs text-muted-foreground">{row.kind}</span>
                    </td>
                    <td data-label="Status" className={td}>
                      <StatusBadge state={row.status} valid={row.valid} />
                      {row.reason ? <span className="reason clamp-2 block text-xs text-muted-foreground" title={row.reason}>{humanReason(row.reason)}</span> : null}
                    </td>
                    <td data-label="Silhouette" className={td}><MetricValue metric={{ value: row.metric_silhouette, reason: row.metric_silhouette_reason }} /></td>
                    <td data-label="ARI" className={td}><MetricValue metric={{ value: row.metric_ari, reason: row.metric_ari_reason }} /></td>
                    <td data-label="Time" className={`${td} tabular`}>{formatSeconds(row.end_to_end_seconds)}</td>
                    <td data-label="Shots" className={td}><CounterValue value={row.shots} /></td>
                    <td className={`${td} text-right`}>
                      <Button variant="ghost" size="sm" className="press" onClick={() => onOpen([row.run_id])}>
                        View<span className="sr-only"> run {shortId(row.run_id)}</span>
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
            {shown < saved.data.length && (
              <div className="mt-4 flex justify-center">
                <Button variant="outline" className="press" onClick={() => setShown((n) => n + PAGE)}>
                  Show {Math.min(PAGE, saved.data.length - shown)} more
                </Button>
              </div>
            )}
          </>
        )}
      </Section>}
    </>
  );
}
