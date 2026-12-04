import type { ReactNode } from "react";
import { CircleAlert, CircleCheck, CircleDashed, CircleHelp, CircleX, Loader, Server, TriangleAlert } from "lucide-react";
import type { Counters, JobState, MetricValue as Metric } from "../api/types";
import { cn } from "@/lib/utils";
import { formatNumber, humanReason } from "../state/format";
import { useSettings } from "../state/settings";

/** The one cluster palette (validated with the dataviz checks): shape and colour both encode the cluster. */
export const CLUSTER_STYLE = [
  { color: "var(--cluster-0)", shape: "circle" },
  { color: "var(--cluster-1)", shape: "square" },
] as const;

export function FixtureBanner({ mode }: { mode: "fixture" | "live" }) {
  if (mode === "live") {
    return (
      <div role="note" className="flex items-start gap-2 rounded-lg border border-success/30 bg-success/10 px-4 py-2.5 text-sm">
        <Server className="mt-0.5 size-4 shrink-0 text-success" aria-hidden="true" />
        <p><strong>Live: runs execute on the backend.</strong> Each run goes through the Python package on the
          server's simulator (ideal or with the declared noise; no hardware) and is saved there as a run record.</p>
      </div>
    );
  }
  return (
    <div role="note" className="flex items-start gap-2 rounded-lg border border-highlight/30 bg-accent px-4 py-2.5 text-sm text-accent-foreground">
      <CircleAlert className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
      <p><strong>Fixture mode: nothing is executed.</strong> Submissions are checked and serialized, then saved example
        records from the real pipeline are replayed (WDBC subsets, ideal and noisy simulation).</p>
    </div>
  );
}

const STATE: Record<JobState | "invalid", { icon: typeof CircleCheck; text: string; tone: string }> = {
  queued: { icon: CircleDashed, text: "queued", tone: "text-muted-foreground" },
  running: { icon: Loader, text: "running", tone: "text-primary" },
  completed: { icon: CircleCheck, text: "completed", tone: "text-success" },
  invalid: { icon: TriangleAlert, text: "completed but invalid", tone: "text-warning" },
  failed: { icon: CircleX, text: "failed", tone: "text-destructive" },
  lost: { icon: CircleHelp, text: "lost: the server stopped and no record was saved", tone: "text-destructive" },
};

/** State in words and an icon, never colour alone. */
export function StatusBadge({ state, valid }: { state: JobState; valid?: boolean | null }) {
  const key = state === "completed" && valid === false ? "invalid" : state;
  const { icon: Icon, text, tone } = STATE[key];
  return (
    <span className={cn("inline-flex items-start gap-1.5 text-sm font-medium", tone)}>
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
      <span>{text}</span>
    </span>
  );
}

/** A metric value, or "unavailable" with its reason. Zero is a real score. */
export function MetricValue({ metric }: { metric: Metric | undefined }) {
  const { decimals } = useSettings().display;
  if (!metric) return <span className="text-muted-foreground">not reported</span>;
  if (metric.value === null) {
    return (
      <span className="italic text-muted-foreground">
        unavailable <span className="reason not-italic">({humanReason(metric.reason) || "no reason given"})</span>
      </span>
    );
  }
  // Scores always show the same number of decimals (0.000, 1.000) so they line up.
  return <span className="tabular">{metric.value.toFixed(decimals)}</span>;
}

/** A number, or `emptyText` (default "unknown") when it was not measured. Zero is shown as 0. */
export function CounterValue({ value, emptyText = "unknown" }: { value: number | null | undefined; emptyText?: string }) {
  const { decimals } = useSettings().display;
  return value === null || value === undefined
    ? <span className="italic text-muted-foreground">{emptyText}</span>
    : <span className="tabular">{formatNumber(value, decimals)}</span>;
}

export function CountersRow({ label, counters }: { label: string; counters: Counters }) {
  const cell = "px-3 py-2 text-right";
  return (
    <tr className="border-b last:border-0">
      <th scope="row" className="px-3 py-2 text-left font-medium">{label}</th>
      <td data-label="Circuits" className={cell}><CounterValue value={counters.circuit_executions} /></td>
      <td data-label="Shots" className={cell}><CounterValue value={counters.shots} /></td>
      <td data-label="Objective evaluations" className={cell}><CounterValue value={counters.objective_evaluations} /></td>
      <td data-label="Gradients" className={cell}><CounterValue value={counters.gradient_evaluations} /></td>
    </tr>
  );
}

export function FieldError({ id, message }: { id: string; message?: string }) {
  if (!message) return null;
  return <p id={id} role="alert" className="reason mt-1 text-sm text-destructive">{message}</p>;
}

export const inputClass = "h-9 w-full rounded-md border border-input bg-card px-3 text-base shadow-xs outline-none transition-colors "
  + "focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/30 aria-invalid:border-destructive sm:text-sm";

/** A labelled number input with its error kept underneath it. Empty input becomes NaN (invalid). */
export function NumberField(props: {
  label: string; value: number; onChange: (v: number) => void; error?: string;
  /** "any" accepts full precision (for example pasted optimizer angles); a number also sets the arrow-key step. */
  step?: number | "any"; min?: number; className?: string;
}) {
  const errorId = `${props.label.replace(/\W+/g, "-").toLowerCase()}-error`;
  return (
    <div className={cn("flex min-w-36 flex-1 flex-col gap-1.5", props.className)}>
      <label className="flex flex-col gap-1.5 text-sm font-medium">
        {props.label}
        <input type="number" inputMode={props.step === "any" || (props.step ?? 1) < 1 ? "decimal" : "numeric"} enterKeyHint="done"
          className={inputClass} value={Number.isFinite(props.value) ? props.value : ""} step={props.step ?? 1} min={props.min}
          aria-invalid={!!props.error} aria-describedby={props.error ? errorId : undefined}
          onChange={(e) => props.onChange(e.target.value === "" ? Number.NaN : Number(e.target.value))} />
      </label>
      <FieldError id={errorId} message={props.error} />
    </div>
  );
}

/** A titled card section; its heading names the region for assistive technology. */
export function Section({ title, description, children, id, actions, className }: {
  title: string; description?: ReactNode; children: ReactNode; id?: string; actions?: ReactNode; className?: string;
}) {
  return (
    <section aria-labelledby={id} className={cn("rounded-xl border bg-card p-5 shadow-xs", className)}>
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 id={id} className="text-base font-semibold tracking-tight">{title}</h2>
          {description && <p className="mt-0.5 text-sm text-muted-foreground">{description}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
}

export function ClusterSizes({ sizes }: { sizes: Record<string, number> | null | undefined }) {
  if (!sizes) return <p className="text-sm text-muted-foreground">No clusters: the run returned no partition.</p>;
  const total = Object.values(sizes).reduce((a, b) => a + b, 0);
  return (
    <ul className="space-y-2.5" aria-label="Cluster sizes">
      {Object.entries(sizes).map(([label, size]) => (
        <li key={label} className="grid grid-cols-[5.5rem_1fr_5.5rem] items-center gap-3 text-sm">
          <span className="text-muted-foreground">Cluster {label}</span>
          <span className="h-2 rounded-full bg-muted" aria-hidden="true">
            <span className="block h-2 rounded-full" style={{ width: `${(100 * size) / Math.max(total, 1)}%`, background: CLUSTER_STYLE[Number(label) % 2]?.color }} />
          </span>
          <span className="tabular text-right">{size} samples</span>
        </li>
      ))}
    </ul>
  );
}

/** Headline number card (Console layout). */
export function StatCard({ label, children, hint }: { label: string; children: ReactNode; hint?: ReactNode }) {
  return (
    <div className="rounded-xl border bg-card p-4 shadow-xs">
      <div className="text-sm text-muted-foreground">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight">{children}</div>
      {hint && <div className="mt-0.5 text-xs text-muted-foreground">{hint}</div>}
    </div>
  );
}
