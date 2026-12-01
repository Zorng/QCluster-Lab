import type { ReactNode } from "react";
import type { Counters, JobState, MetricValue as Metric } from "../api/types";
import { formatNumber, humanReason } from "../state/format";

/** The one cluster palette (validated with the dataviz checks): shape and colour both encode the cluster. */
export const CLUSTER_STYLE = [
  { color: "#257de0", shape: "circle" },
  { color: "#f47230", shape: "square" },
] as const;

export function FixtureBanner({ mode }: { mode: "fixture" | "live" }) {
  if (mode !== "fixture") return null;
  return (
    <div className="fixture-banner" role="note">
      <strong>Fixture mode: nothing is executed.</strong> Submissions are checked and serialized, then
      saved example records from the real pipeline are replayed (12-sample WDBC subsets, ideal simulation).
    </div>
  );
}

const STATE_TEXT: Record<JobState | "invalid", { icon: string; text: string }> = {
  queued: { icon: "◌", text: "queued" },
  running: { icon: "◔", text: "running" },
  completed: { icon: "●", text: "completed" },
  invalid: { icon: "▲", text: "completed but invalid" },
  failed: { icon: "✕", text: "failed" },
  lost: { icon: "?", text: "lost: the server stopped and no record was saved" },
};

/** State in words and an icon, never colour alone. */
export function StatusBadge({ state, valid }: { state: JobState; valid?: boolean | null }) {
  const key = state === "completed" && valid === false ? "invalid" : state;
  const { icon, text } = STATE_TEXT[key];
  return (
    <span className={`badge badge-${key}`}>
      <span aria-hidden="true">{icon}</span> {text}
    </span>
  );
}

/** A metric value, or "unavailable" with its reason. Zero is a real score. */
export function MetricValue({ metric }: { metric: Metric | undefined }) {
  if (!metric) return <span className="muted">not reported</span>;
  if (metric.value === null) {
    return (
      <span className="unavailable">
        unavailable <span className="muted">({humanReason(metric.reason) || "no reason given"})</span>
      </span>
    );
  }
  // Scores always show three decimals (0.000, 1.000) so they line up; counts use formatNumber.
  return <span className="value">{metric.value.toFixed(3)}</span>;
}

/** A number, or `emptyText` (default "unknown") when it was not measured. Zero is shown as 0. */
export function CounterValue({ value, emptyText = "unknown" }: { value: number | null | undefined; emptyText?: string }) {
  return value === null || value === undefined
    ? <span className="unavailable">{emptyText}</span>
    : <span>{formatNumber(value)}</span>;
}

export function CountersRow({ label, counters }: { label: string; counters: Counters }) {
  return (
    <tr>
      <th scope="row">{label}</th>
      <td data-label="Circuits"><CounterValue value={counters.circuit_executions} /></td>
      <td data-label="Shots"><CounterValue value={counters.shots} /></td>
      <td data-label="Objective evaluations"><CounterValue value={counters.objective_evaluations} /></td>
      <td data-label="Gradients"><CounterValue value={counters.gradient_evaluations} /></td>
    </tr>
  );
}

export function FieldError({ id, message }: { id: string; message?: string }) {
  if (!message) return null;
  return (
    <p className="field-error" id={id} role="alert">
      {message}
    </p>
  );
}

/** A labelled number input with its error kept underneath it. Empty input becomes NaN (invalid). */
export function NumberField(props: {
  label: string; value: number; onChange: (v: number) => void; error?: string; step?: number; min?: number;
}) {
  const errorId = `${props.label.replace(/\W+/g, "-").toLowerCase()}-error`;
  return (
    <div className="field-wrap">
      <label className="field">
        {props.label}
        <input type="number" inputMode={(props.step ?? 1) < 1 ? "decimal" : "numeric"} enterKeyHint="done"
          value={Number.isFinite(props.value) ? props.value : ""} step={props.step ?? 1} min={props.min}
          aria-invalid={!!props.error} aria-describedby={props.error ? errorId : undefined}
          onChange={(e) => props.onChange(e.target.value === "" ? Number.NaN : Number(e.target.value))} />
      </label>
      <FieldError id={errorId} message={props.error} />
    </div>
  );
}

export function Section({ title, children, id }: { title: string; children: ReactNode; id?: string }) {
  return (
    <section className="panel" aria-labelledby={id}>
      <h2 id={id}>{title}</h2>
      {children}
    </section>
  );
}

export function ClusterSizes({ sizes }: { sizes: Record<string, number> | null | undefined }) {
  if (!sizes) return <p className="muted">No clusters: the run returned no partition.</p>;
  const total = Object.values(sizes).reduce((a, b) => a + b, 0);
  return (
    <ul className="sizes" aria-label="Cluster sizes">
      {Object.entries(sizes).map(([label, size]) => (
        <li key={label}>
          <span className="size-label">Cluster {label}</span>
          <span className="size-bar" aria-hidden="true"
            style={{ width: `${(100 * size) / Math.max(total, 1)}%`, background: CLUSTER_STYLE[Number(label) % 2]?.color ?? "#9c9c9c" }} />
          <span>{size} samples</span>
        </li>
      ))}
    </ul>
  );
}
