import { useCallback, useEffect, useState } from "react";
import { ApiError, type ApiClient, type RunStatus, type RunSummaryRow } from "../api/types";
import { CounterValue, MetricValue, Section, StatusBadge } from "../components/common";
import { METHOD_LABELS, describeError, formatSeconds, humanReason, shortId } from "../state/format";
import type { Loadable } from "../state/loadable";
import { usePolling } from "../state/usePolling";

const FINISHED = new Set(["completed", "failed", "lost"]);
const PAGE = 50;   // saved runs shown at a time; the live API pages with ?limit=&cursor= (#26)

interface Props {
  api: ApiClient;
  comparisonId: string | null;
  pollIntervalMs: number;
  onOpen: (runIds: string[]) => void;
  /** Where the empty state sends the user. */
  onNewExperiment?: () => void;
}

export function RunsScreen({ api, comparisonId, pollIntervalMs, onOpen, onNewExperiment }: Props) {
  const [statuses, setStatuses] = useState<RunStatus[] | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [saved, setSaved] = useState<Loadable<RunSummaryRow[]>>({ status: "loading" });
  const [shown, setShown] = useState(PAGE);
  const [reload, setReload] = useState(0);
  const allFinished = statuses !== null && statuses.every((s) => FINISHED.has(s.state));
  const comparable = (statuses ?? []).filter((s) => s.state !== "lost");   // a lost run has no record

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

  useEffect(() => {
    let cancelled = false;
    setSaved({ status: "loading" });
    api.listRuns().then(
      (rows) => !cancelled && setSaved({ status: "ready", data: rows }),
      (error) => !cancelled && setSaved({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, allFinished, reload]);

  return (
    <>
      {comparisonId && (
        <Section title={`Comparison ${comparisonId}`} id="current-title">
          {api.mode === "fixture" && (
            <p className="muted">
              Fixture mode: these are saved example records, not runs of your settings. Each results page
              shows the settings the record was really produced with.
            </p>
          )}
          <div aria-live="polite">
            {statuses === null && <p role="status">Submitting…</p>}
            {pollError && <p role="alert" className="reason">Status check failed: {pollError}</p>}
            {statuses && (
              <table className="stack-sm">
                <thead>
                  <tr><th scope="col">Method</th><th scope="col">Run</th><th scope="col">Status</th><th scope="col">Stage</th><th scope="col"><span className="sr-only">Open</span></th></tr>
                </thead>
                <tbody>
                  {statuses.map((s) => (
                    <tr key={s.run_id}>
                      <td data-label="Method">{METHOD_LABELS[s.method] ?? humanReason(s.method)}</td>
                      <td data-label="Run"><code title={s.run_id}>{shortId(s.run_id)}</code></td>
                      <td data-label="Status"><StatusBadge state={s.state} /></td>
                      <td data-label="Stage" className="reason">{s.stage ? humanReason(s.stage) : "—"}</td>
                      <td>
                        <button type="button" disabled={!FINISHED.has(s.state) || s.state === "lost"} onClick={() => onOpen([s.run_id])}>
                          View<span className="sr-only"> {METHOD_LABELS[s.method] ?? s.method} run</span>
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {allFinished && comparable.length > 1 && (
              <button type="button" className="primary" onClick={() => onOpen(comparable.map((s) => s.run_id))}>
                Compare these {comparable.length} runs
              </button>
            )}
            {allFinished && comparable.length < statuses!.length && (
              <p className="muted">Lost runs have no saved record, so they are left out of the comparison.</p>
            )}
          </div>
        </Section>
      )}

      <Section title="Saved runs" id="saved-title">
        {saved.status === "loading" && <p role="status">Loading saved runs…</p>}
        {saved.status === "error" && (
          <div role="alert">
            <p className="reason">Could not load saved runs: {saved.message}</p>
            <button type="button" onClick={() => setReload((n) => n + 1)}>Try again</button>
          </div>
        )}
        {saved.status === "ready" && saved.data.length === 0 && (
          <div className="empty">
            <p>No runs yet. Run an experiment to see results here.</p>
            {onNewExperiment && <button type="button" className="primary" onClick={onNewExperiment}>Set up an experiment</button>}
          </div>
        )}
        {saved.status === "ready" && saved.data.length > 0 && (
          <>
            <p className="muted">
              Showing {Math.min(shown, saved.data.length).toLocaleString("en-US")} of {saved.data.length.toLocaleString("en-US")} runs, newest first.
            </p>
            <table className="stack-sm">
              <thead>
                <tr>
                  <th scope="col">Run</th><th scope="col">Status</th><th scope="col">Silhouette</th><th scope="col">ARI</th>
                  <th scope="col">Time</th><th scope="col">Shots</th><th scope="col"><span className="sr-only">Open</span></th>
                </tr>
              </thead>
              <tbody>
                {saved.data.slice(0, shown).map((row) => (
                  <tr key={row.run_id}>
                    <td data-label="Run">
                      {METHOD_LABELS[row.method] ?? humanReason(row.method)}{" "}
                      <code title={row.run_id}>{shortId(row.run_id)}</code> <span className="muted">{row.kind}</span>
                    </td>
                    <td data-label="Status">
                      <StatusBadge state={row.status} valid={row.valid} />
                      {row.reason ? <span className="muted reason clamp" title={row.reason}> {humanReason(row.reason)}</span> : null}
                    </td>
                    <td data-label="Silhouette"><MetricValue metric={{ value: row.metric_silhouette, reason: row.metric_silhouette_reason }} /></td>
                    <td data-label="ARI"><MetricValue metric={{ value: row.metric_ari, reason: row.metric_ari_reason }} /></td>
                    <td data-label="Time">{formatSeconds(row.end_to_end_seconds)}</td>
                    <td data-label="Shots"><CounterValue value={row.shots} /></td>
                    <td>
                      <button type="button" onClick={() => onOpen([row.run_id])}>
                        View<span className="sr-only"> run {shortId(row.run_id)}</span>
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {shown < saved.data.length && (
              <div className="actions">
                <button type="button" onClick={() => setShown((n) => n + PAGE)}>
                  Show {Math.min(PAGE, saved.data.length - shown)} more
                </button>
              </div>
            )}
          </>
        )}
      </Section>
    </>
  );
}
