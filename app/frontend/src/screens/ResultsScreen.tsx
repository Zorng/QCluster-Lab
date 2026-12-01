import { useEffect, useState, type ReactNode } from "react";
import { EXPORT_FILES, type ApiClient, type ExportFile, type RunEnvelope, type RunRecord } from "../api/types";
import { ClusterSizes, CounterValue, CountersRow, MetricValue, Section, StatusBadge } from "../components/common";
import { ProjectionPlot } from "../components/ProjectionPlot";
import { METHOD_LABELS, describeError, formatNumber, formatSeconds, humanReason, shortId } from "../state/format";
import type { Loadable } from "../state/loadable";

const COST_NOTES: Record<string, string> = {
  kmeans: "K-Means SSE in its input space",
  spectral: "not reported: spectral clustering does not optimize a comparable cost",
  qaoa: "Similarity cut + balance penalty of the selected assignment",
  fixture: "Synthetic fixture objective",
};

interface Props {
  api: ApiClient;
  runIds: string[];
  onBack: () => void;
  onOpen: (runIds: string[]) => void;
}

export function ResultsScreen({ api, runIds, onBack, onOpen }: Props) {
  const [runs, setRuns] = useState<Loadable<RunEnvelope[]>>({ status: "loading" });
  useEffect(() => {
    let cancelled = false;
    setRuns({ status: "loading" });
    Promise.all(runIds.map((id) => api.getRun(id))).then(
      (data) => !cancelled && setRuns({ status: "ready", data }),
      (error) => !cancelled && setRuns({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, runIds]);

  return (
    <>
      <div className="actions"><button type="button" onClick={onBack}>← Back to runs</button></div>
      {runs.status === "loading" && <p role="status">Loading results…</p>}
      {runs.status === "error" && <p role="alert">Could not load the results: {runs.message}</p>}
      {runs.status === "ready" && runs.data.length === 1 && <RunDetail api={api} run={runs.data[0]} />}
      {runs.status === "ready" && runs.data.length > 1 && <ComparisonTable runs={runs.data} onOpen={onOpen} />}
    </>
  );
}

/** Read from the record's own execution block, so an unfamiliar method is not mislabelled. */
function executionLabel(run: RunEnvelope): string {
  const execution = run.record.configuration.execution;
  if (run.record.kind === "fixture") return "Synthetic fixture run (predetermined outcome)";
  if (execution?.mode === "simulation") {
    const qubits = execution.qubits === undefined ? "" : ` · ${execution.qubits} qubits`;
    return `Ideal simulation (${execution.backend ?? "simulator"}) · hardware: ${execution.hardware ? "yes" : "no"}${qubits}`;
  }
  if (execution?.mode === "classical") return "Classical computation · no quantum resources";
  return `Execution mode: ${execution?.mode ?? "not recorded"}`;
}

/** Say plainly when an optimizer used its whole budget; keep the backend's own wording too. */
function optimizerSummary(r: RunRecord): string {
  const method = r.configuration.optimizer?.method;
  if (!method) return "fixed parameters (no optimizer)";
  const used = r.outputs.optimizer?.resources.objective_evaluations;
  const budget = r.configuration.budget?.max_objective_evaluations;
  const reason = humanReason(r.outputs.optimizer?.termination_reason);
  const usage = used != null && budget != null
    ? `${used} of ${budget} evaluations${used >= budget ? " (full budget used)" : ""}` : "";
  return [method.toUpperCase(), usage, reason && `stop reason: ${reason}`].filter(Boolean).join(" · ");
}

function RunDetail({ api, run }: { api: ApiClient; run: RunEnvelope }) {
  const r = run.record;
  const { partition, solver, qaoa } = r.outputs;
  const fs = qaoa?.final_sampling;
  const references = r.outputs.evaluation?.reference_labels;
  const referenceMap = references
    ? Object.fromEntries(references.sample_ids.map((id, i) => [id, references.diagnosis[i]]))
    : null;
  const selection = r.dataset.selection;

  return (
    <>
      <Section title={`${METHOD_LABELS[run.method] ?? run.method} · ${r.kind}`} id="run-title">
        <p>Run <code>{r.run_id}</code></p>
        <p><StatusBadge state={run.state} valid={r.validity.valid} />
          {r.validity.reason && r.validity.reason !== r.failure_reason && (
            <span className="muted reason"> — {humanReason(r.validity.reason)}</span>)}</p>
        {r.failure_reason && <p role="alert" className="reason">Failure: {r.failure_reason}</p>}
        <p className="execution">{executionLabel(run)}</p>
        {selection && (
          <p className="muted">
            Dataset {r.dataset.id} · subset of {selection.n_samples} samples, seed {selection.seed} · labels used for selection: {String(selection.labels_used)}
          </p>
        )}
      </Section>

      <Section title="Clusters" id="clusters-title">
        <ClusterSizes sizes={partition?.cluster_sizes} />
        {partition?.singleton_count != null && <p className="muted">Singletons: {partition.singleton_count}</p>}
      </Section>

      <Section title="Metrics" id="metrics-title">
        <table>
          <tbody>
            <tr><th scope="row">Silhouette (shared scaled original space)</th><td><MetricValue metric={r.metrics.silhouette} /></td></tr>
            <tr><th scope="row">ARI against reference diagnoses</th><td><MetricValue metric={r.metrics.ari} /></td></tr>
            <tr><th scope="row">Davies–Bouldin</th><td><span className="unavailable">unavailable</span> <span className="muted">(planned)</span></td></tr>
            <tr>
              <th scope="row">Own cost <span className="muted">({COST_NOTES[run.method] ?? "method cost"}; not comparable across methods)</span></th>
              <td><CounterValue value={solver?.objective_value} emptyText="not reported" /></td>
            </tr>
          </tbody>
        </table>
      </Section>

      {qaoa && (
        <Section title="QAOA details" id="qaoa-title">
          {fs ? (
            <dl className="facts">
              <dt>Selected assignment</dt>
              <dd>
                <code>{fs.selected?.bitstring ?? "none"}</code> · cost {formatNumber(fs.selected?.cost)} ·{" "}
                {formatNumber(fs.selected?.count)} of {formatNumber(fs.shots)} shots
              </dd>
              <dt>Sampled mean cost</dt>
              <dd>{formatNumber(fs.sampled_mean_cost)} <span className="muted">(estimates the expectation; not the answer’s cost)</span></dd>
              <dt>Most frequent string</dt>
              <dd><code>{fs.most_frequent.bitstring}</code> · {formatNumber(fs.most_frequent.count)} shots <span className="muted">(for contrast only)</span></dd>
              <dt>Two-group shots</dt><dd>{formatNumber(fs.valid_shots)} of {formatNumber(fs.shots)}</dd>
              <dt>Selection policy</dt><dd><code>{fs.policy}</code></dd>
              <dt>Ideal expected cost</dt><dd>{formatNumber(qaoa.ideal_expected_cost)} <span className="muted">(uncharged simulator diagnostic)</span></dd>
              <dt>Circuit</dt>
              <dd>{qaoa.circuit.resources.qubits} qubits · {qaoa.circuit.p} {qaoa.circuit.p === 1 ? "layer" : "layers"} · {qaoa.circuit.resources.rzz_per_layer} two-qubit gates per layer</dd>
              <dt>Optimizer</dt><dd>{optimizerSummary(r)}</dd>
            </dl>
          ) : <p className="muted">No final sampling: the run ended before it.</p>}
        </Section>
      )}

      <Section title="Display projection" id="projection-title">
        <ProjectionPlot projection={run.display_projection} sampleIds={r.sample_ids}
          labels={solver?.labels ?? null} references={referenceMap} />
      </Section>

      <Section title="Resources and time" id="resources-title">
        <div className="table-scroll">
          <table className="stack-sm">
            <thead><tr><th scope="col">Phase</th><th scope="col">Circuits</th><th scope="col">Shots</th><th scope="col">Objective evaluations</th><th scope="col">Gradients</th></tr></thead>
            <tbody>
              <CountersRow label="Training" counters={r.resources.training} />
              <CountersRow label="Final sampling" counters={r.resources.final} />
              <CountersRow label="Total" counters={r.resources.total} />
            </tbody>
          </table>
        </div>
        {Object.entries(r.resources.unavailable).map(([phase, note]) => (
          <p key={phase} className="muted">{phase}: {note}</p>
        ))}
        <p>
          {formatSeconds(r.timing.end_to_end_seconds)} from preprocessing to partition · metrics {formatSeconds(r.timing.metrics_seconds)}
          <span className="muted"> (boundary: {r.timing.boundary})</span>
        </p>
        <p className="muted">
          Stages: {Object.entries(r.timing.components_seconds).map(([k, v]) => `${k} ${formatSeconds(v)}`).join(" · ") || "none recorded"}
        </p>
      </Section>

      <Section title="Provenance and export" id="export-title">
        <p className="muted">
          Commit <code>{r.code.commit?.slice(0, 7) ?? "unknown"}</code>{r.code.dirty ? " (uncommitted changes)" : ""} ·
          dataset checksum {r.dataset.sha256 ? <code>{r.dataset.sha256.slice(0, 8)}…</code> : "none (synthetic)"} ·
          seeds {Object.entries(r.seeds).map(([k, v]) => `${k}=${v ?? "unused"}`).join(", ")}
        </p>
        <details>
          <summary>Configuration snapshot (JSON)</summary>
          <pre>{JSON.stringify(r.configuration, null, 2)}</pre>
        </details>
        <Exports api={api} runId={r.run_id} />
      </Section>
    </>
  );
}

function Exports({ api, runId }: { api: ApiClient; runId: string }) {
  const [message, setMessage] = useState<string | null>(null);
  const download = async (file: ExportFile) => {
    try {
      const blob = await api.exportFile(runId, file);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${runId}-${file}`;
      document.body.appendChild(link);   // Firefox ignores clicks on detached links
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);   // let the browser start reading first
      setMessage(`Downloaded ${runId}-${file}`);
    } catch (error) {
      setMessage(describeError(error));
    }
  };
  return (
    <div className="actions">
      {EXPORT_FILES.map((file) => (
        <button key={file} type="button" onClick={() => void download(file)}>{file}</button>
      ))}
      <span role="status" className="muted">{message}</span>
    </div>
  );
}

/** Rows of the comparison table: one label and one renderer each, so they cannot drift apart. */
const COMPARISON_ROWS: { label: string; render: (run: RunEnvelope) => ReactNode }[] = [
  { label: "Status", render: (run) => <StatusBadge state={run.state} valid={run.record.validity.valid} /> },
  { label: "Cluster sizes", render: (run) => {
    const sizes = run.record.outputs.partition?.cluster_sizes;
    return sizes ? Object.values(sizes).join(" / ") : "—";
  } },
  { label: "Silhouette", render: (run) => <MetricValue metric={run.record.metrics.silhouette} /> },
  { label: "ARI", render: (run) => <MetricValue metric={run.record.metrics.ari} /> },
  { label: "Own cost (not comparable across methods)",
    render: (run) => <CounterValue value={run.record.outputs.solver?.objective_value} emptyText="not reported" /> },
  { label: "Time", render: (run) => formatSeconds(run.record.timing.end_to_end_seconds) },
  { label: "Circuits", render: (run) => <CounterValue value={run.record.resources.total.circuit_executions} /> },
  { label: "Shots", render: (run) => <CounterValue value={run.record.resources.total.shots} /> },
];

function ComparisonTable({ runs, onOpen }: { runs: RunEnvelope[]; onOpen: (ids: string[]) => void }) {
  return (
    <Section title="Comparison" id="comparison-title">
      <p className="muted">One column per run on the same subset. Runs are never averaged or combined into one score.</p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Measure</th>
              {runs.map((run) => (
                <th key={run.run_id} scope="col">
                  {METHOD_LABELS[run.method] ?? run.method}<br />
                  <button type="button" className="link" onClick={() => onOpen([run.run_id])}>
                    <code>{shortId(run.run_id)}</code>
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {COMPARISON_ROWS.map((row) => (
              <tr key={row.label}><th scope="row">{row.label}</th>{runs.map((run) => <td key={run.run_id}>{row.render(run)}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}
