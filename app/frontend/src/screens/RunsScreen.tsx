import { useCallback, useEffect, useState } from "react";
import { ApiError, type ApiClient, type RunStatus, type RunSummaryRow } from "../api/types";
import { CounterValue, MetricValue, Section, StatusBadge } from "../components/common";
import { METHOD_LABELS, describeError, formatSeconds, humanReason, shortId } from "../state/format";
import type { Loadable } from "../state/loadable";
import { usePolling } from "../state/usePolling";

const FINISHED = new Set(["completed", "failed", "lost"]);

interface Props {
  api: ApiClient;
  comparisonId: string | null;
  pollIntervalMs: number;
  onOpen: (runIds: string[]) => void;
}

export function RunsScreen({ api, comparisonId, pollIntervalMs, onOpen }: Props) {
  const [statuses, setStatuses] = useState<RunStatus[] | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [saved, setSaved] = useState<Loadable<RunSummaryRow[]>>({ status: "loading" });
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
    api.listRuns().then(
      (rows) => !cancelled && setSaved({ status: "ready", data: rows }),
      (error) => !cancelled && setSaved({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, allFinished]);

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
            {pollError && <p role="alert">Status check failed: {pollError}</p>}
            {statuses && (
              <div className="table-scroll">
              <table>
                <thead>
                  <tr><th scope="col">Method</th><th scope="col">Run</th><th scope="col">Status</th><th scope="col">Stage</th><th scope="col"><span className="sr-only">Open</span></th></tr>
                </thead>
                <tbody>
                  {statuses.map((s) => (
                    <tr key={s.run_id}>
                      <td>{METHOD_LABELS[s.method] ?? s.method}</td>
                      <td><code title={s.run_id}>{shortId(s.run_id)}</code></td>
                      <td><StatusBadge state={s.state} /></td>
                      <td>{s.stage ?? "—"}</td>
                      <td>
                        <button type="button" disabled={!FINISHED.has(s.state) || s.state === "lost"} onClick={() => onOpen([s.run_id])}>
                          View
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </div>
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
        {saved.status === "error" && <p role="alert">Could not load saved runs: {saved.message}</p>}
        {saved.status === "ready" && saved.data.length === 0 && <p>No runs yet. Run an experiment to see results.</p>}
        {saved.status === "ready" && saved.data.length > 0 && (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Run</th><th scope="col">Status</th><th scope="col">Silhouette</th><th scope="col">ARI</th>
                  <th scope="col">Time</th><th scope="col">Shots</th><th scope="col"><span className="sr-only">Open</span></th>
                </tr>
              </thead>
              <tbody>
                {saved.data.map((row) => (
                  <tr key={row.run_id}>
                    <td>
                      {METHOD_LABELS[row.method] ?? row.method}{" "}
                      <code title={row.run_id}>{shortId(row.run_id)}</code> <span className="muted">{String(row.kind)}</span>
                    </td>
                    <td>
                      <StatusBadge state={row.status} valid={row.valid} />
                      {row.reason ? <span className="muted"> {humanReason(row.reason)}</span> : null}
                    </td>
                    <td><MetricValue metric={{ value: row.metric_silhouette, reason: row.metric_silhouette_reason }} /></td>
                    <td><MetricValue metric={{ value: row.metric_ari, reason: row.metric_ari_reason }} /></td>
                    <td>{formatSeconds(row.end_to_end_seconds)}</td>
                    <td><CounterValue value={row.shots} /></td>
                    <td><button type="button" onClick={() => onOpen([row.run_id])}>View</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Section>
    </>
  );
}
