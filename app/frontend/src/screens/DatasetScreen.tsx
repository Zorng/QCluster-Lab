import { CircleCheck, CircleX, Loader } from "lucide-react";
import type { Capabilities, DatasetSummary, DatasetValidation } from "../api/types";
import { Section } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { Loadable } from "../state/loadable";

interface Props {
  datasets: Loadable<DatasetSummary[]>;
  capabilities: Capabilities | null;
  selected: string;
  validation: Loadable<DatasetValidation>;
  onSelect: (datasetId: string) => void;
  onRetry: () => void;
  /** Its own Continue button; the guided pipeline navigates instead. */
  onContinue?: () => void;
}

const optionClass = "flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors has-[:checked]:border-primary has-[:checked]:bg-secondary/60 hover:bg-muted/60";

export function DatasetScreen({ datasets, capabilities, selected, validation, onSelect, onRetry, onContinue }: Props) {
  const upload = capabilities?.options.find((o) => o.id === "csv_upload");
  return (
    <>
      <Section title="Choose data" id="dataset-title" description="Clustering never sees the diagnoses; they are kept for evaluation only.">
        {datasets.status === "loading" && <p role="status" className="text-sm text-muted-foreground">Loading datasets…</p>}
        {datasets.status === "error" && <p role="alert" className="reason text-sm text-destructive">Could not load datasets: {datasets.message}</p>}
        {datasets.status === "ready" && (
          <fieldset className="space-y-2">
            <legend className="sr-only">Dataset</legend>
            {datasets.data.map((d) => (
              <label key={d.dataset_id} className={optionClass}>
                <input type="radio" name="dataset" value={d.dataset_id} checked={selected === d.dataset_id}
                  onChange={() => onSelect(d.dataset_id)} className="mt-1 size-4 accent-primary" />
                <span className="min-w-0">
                  <span className="block font-medium">{d.name}</span>
                  <span className="block text-sm text-muted-foreground">{d.license}{d.n_rows ? ` · ${d.n_rows} rows` : ""}{d.demo ? ` · ${d.demo}` : ""}</span>
                </span>
              </label>
            ))}
            <label className={cn(optionClass, "cursor-not-allowed opacity-60 hover:bg-transparent")}>
              <input type="radio" name="dataset" disabled aria-describedby="upload-reason" className="mt-1 size-4" />
              <span>
                <span className="flex items-center gap-2 font-medium">Upload CSV
                  <span className="rounded-full bg-muted px-2 py-0.5 text-xs font-medium text-muted-foreground">planned</span></span>
                <span className="block text-sm text-muted-foreground" id="upload-reason">{upload?.reason ?? "Not available yet"}</span>
              </span>
            </label>
          </fieldset>
        )}
      </Section>

      <Section title="Validation" id="validation-title">
        <div aria-live="polite">
          {validation.status === "loading" && (
            <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground"><Loader className="size-4 animate-spin motion-reduce:animate-none" aria-hidden="true" />Validating…</p>
          )}
          {validation.status === "error" && (
            <div role="alert" className="space-y-3">
              <p className="reason text-sm text-destructive">Validation could not run: {validation.message}</p>
              <Button variant="outline" onClick={onRetry}>Try again</Button>
            </div>
          )}
          {validation.status === "ready" && <ValidationResult v={validation.data} />}
        </div>
        {onContinue && (
          <div className="mt-5 flex justify-end">
            <Button className="press" onClick={onContinue} disabled={validation.status !== "ready" || !validation.data.valid}>
              Continue to features
            </Button>
          </div>
        )}
      </Section>
    </>
  );
}

const SHOWN_PROBLEMS = 10;

function ProblemItem({ p }: { p: DatasetValidation["problems"][number] }) {
  return (
    <li className="reason">
      {p.row !== null && <>Row {p.row}</>}{p.column && <>, column <code className="rounded bg-muted px-1 font-mono text-xs">{p.column}</code></>}: {p.message}{" "}
      <span className="text-muted-foreground">({p.code})</span>
    </li>
  );
}

function ValidationResult({ v }: { v: DatasetValidation }) {
  if (!v.valid) {
    const extra = v.problems.slice(SHOWN_PROBLEMS);
    return (
      <div className="space-y-3 rounded-lg border border-destructive/30 bg-destructive/5 p-4 text-sm">
        <p className="flex items-center gap-2 font-semibold text-destructive"><CircleX className="size-4" aria-hidden="true" />Validation failed.</p>
        <p className="text-muted-foreground">Fix the file and validate again; nothing can run on it.</p>
        <p>{v.problems.length === 1 ? "1 problem" : `${v.problems.length.toLocaleString("en-US")} problems`}:</p>
        <ul className="list-disc space-y-1 pl-5">
          {v.problems.slice(0, SHOWN_PROBLEMS).map((p, i) => <ProblemItem key={i} p={p} />)}
        </ul>
        {extra.length > 0 && (
          <details>
            <summary className="cursor-pointer font-medium">Show the other {extra.length.toLocaleString("en-US")} problems</summary>
            <ul className="mt-2 list-disc space-y-1 pl-5">{extra.map((p, i) => <ProblemItem key={i} p={p} />)}</ul>
          </details>
        )}
      </div>
    );
  }
  const c = v.checks!;
  const facts: [string, React.ReactNode][] = [
    ["Rows", v.n_rows],
    ["Numeric features", v.features.length],
    ["Unique IDs", c.unique_ids ? "yes" : "no"],
    ["Missing values", `${c.missing_values} (policy: rejected, no imputation)`],
    ["Checksum", <><code className="font-mono text-xs">{v.source.sha256?.slice(0, 8)}…</code> {v.source.checksum_matches_documented ? "matches data/README.md" : "does not match the documented checksum"}</>],
  ];
  return (
    <div className="space-y-4">
      <p className="flex items-center gap-2 text-sm font-semibold text-success"><CircleCheck className="size-4" aria-hidden="true" />Validation passed.</p>
      <dl className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {facts.map(([k, val]) => (
          <div key={k} className="rounded-lg bg-muted/60 px-3 py-2">
            <dt className="text-xs text-muted-foreground">{k}</dt>
            <dd className="tabular text-sm font-medium">{val}</dd>
          </div>
        ))}
        {v.reference && (
          <div className="rounded-lg border border-highlight/30 bg-accent px-3 py-2 sm:col-span-2 lg:col-span-1">
            <dt className="text-xs text-accent-foreground">Reference column</dt>
            <dd className="text-sm text-accent-foreground">
              “{v.reference.name}” ({Object.entries(v.reference.counts).map(([k, n]) => `${k} ${n}`).join(" / ")}):
              evaluation only, never a feature
            </dd>
          </div>
        )}
      </dl>
    </div>
  );
}
