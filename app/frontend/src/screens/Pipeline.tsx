// The guided experiment pipeline's frame: the stepper, each stage's inputs → settings → expected
// output, the compact experiment summary, the configuration review and the grouped results.
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ArrowLeft, ArrowRight, Check, CircleDot, Pencil, RotateCcw, TriangleAlert, X } from "lucide-react";
import type { ApiClient, DatasetValidation } from "../api/types";
import { Section } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { METHOD_LABELS } from "../state/format";
import { NOISE_LABELS, OPTIMIZER_LABELS, serializeForm, type FieldErrors, type FormState } from "../state/form";
import {
  STAGES, STAGE_LABELS, canOpen, clusteringOutline, errorsFor, expectedOutput, methodLines, needsReview, stageStatus, summaryItems,
  type Stage, type StageStatus, type WizardState,
} from "../state/experiment";
import { RunBar } from "./ExperimentScreen";
import { ResultsScreen } from "./ResultsScreen";
import { DiagnosticProgress } from "./Zne";
import { RunsScreen } from "./RunsScreen";

const STATUS_TEXT: Record<StageStatus, string> = {
  complete: "complete", needs_review: "needs review", error: "has a problem", current: "current step", upcoming: "not started",
};

function StatusIcon({ status, index }: { status: StageStatus; index: number }) {
  const base = "grid size-6 shrink-0 place-items-center rounded-full text-xs font-semibold";
  if (status === "complete") return <span className={cn(base, "bg-success text-white")}><Check className="size-3.5" aria-hidden="true" /></span>;
  if (status === "needs_review") return <span className={cn(base, "bg-warning/15 text-warning ring-1 ring-warning/50")}><TriangleAlert className="size-3.5" aria-hidden="true" /></span>;
  if (status === "error") return <span className={cn(base, "bg-destructive/10 text-destructive ring-1 ring-destructive/50")}><X className="size-3.5" aria-hidden="true" /></span>;
  if (status === "current") return <span className={cn(base, "bg-primary text-primary-foreground")}>{index + 1}</span>;
  return <span className={cn(base, "bg-muted text-muted-foreground ring-1 ring-border")}>{index + 1}</span>;
}

export function Stepper({ form, errors, wizard, finished, onOpen }: {
  form: FormState | null; errors: FieldErrors; wizard: WizardState; finished: boolean; onOpen: (stage: Stage) => void;
}) {
  return (
    <nav aria-label="Experiment pipeline" className="overflow-x-auto rounded-xl border bg-card px-2 py-2 shadow-xs">
      <ol className="flex min-w-max items-center gap-1">
        {STAGES.map((stage, i) => {
          const status = stageStatus(stage, form, errors, wizard, finished);
          const open = canOpen(stage, form, wizard);
          return (
            <li key={stage} className="flex items-center gap-1">
              {i > 0 && <span className={cn("h-px w-4 lg:w-6", status === "upcoming" ? "bg-border" : "bg-primary/40")} aria-hidden="true" />}
              <button type="button" disabled={!open} onClick={() => onOpen(stage)} aria-current={status === "current" ? "step" : undefined}
                className={cn("press flex items-center gap-2 rounded-lg px-2 py-1.5 text-sm disabled:cursor-not-allowed disabled:opacity-50",
                  status === "current" ? "bg-secondary font-medium text-secondary-foreground" : "enabled:hover:bg-muted")}>
                <StatusIcon status={status} index={i} />
                <span>{STAGE_LABELS[stage]}</span>
                <span className="sr-only">({STATUS_TEXT[status]})</span>
              </button>
            </li>
          );
        })}
      </ol>
    </nav>
  );
}

/** A stage's expected output; Clustering's is one bullet per method rather than one long line. */
function Expected({ stage, form, validation }: { stage: Stage; form: FormState; validation: DatasetValidation | null }) {
  if (stage !== "clustering") return <>{expectedOutput(stage, form, validation)}</>;
  const { head, items } = clusteringOutline(form);
  return (
    <>
      {head}
      <ul className="mt-1 list-disc space-y-0.5 pl-5">{items.map((item) => <li key={item}>{item}</li>)}</ul>
    </>
  );
}

/** One stage: what comes in, its settings, and what it is expected to produce. */
export function StageFrame({ stage, form, validation, wizard, errors, children, onBack, onContinue, continueLabel, continueBlockers }: {
  stage: Stage; form: FormState; validation: DatasetValidation | null; wizard: WizardState; errors: FieldErrors;
  children: ReactNode; onBack?: () => void; onContinue?: () => void; continueLabel?: string; continueBlockers: string[];
}) {
  const index = STAGES.indexOf(stage);
  const input = index === 0 ? "The dataset file, checked against its documented checksum" : <Expected stage={STAGES[index - 1]} form={form} validation={validation} />;
  const review = needsReview(stage, form, wizard);
  const stageErrors = errorsFor(stage, errors);
  return (
    <div className="space-y-5">
      <section aria-labelledby="stage-title" className="rounded-xl border bg-card p-5 shadow-xs">
        <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Step {index + 1} of {STAGES.length}</p>
        <h2 id="stage-title" className="text-lg font-semibold tracking-tight">{STAGE_LABELS[stage]}</h2>
        <dl className="mt-3 grid gap-2 text-sm md:grid-cols-[auto_1fr] md:gap-x-4">
          <dt className="font-medium text-muted-foreground">Input</dt>
          <dd>{input}</dd>
          <dt className="font-medium text-muted-foreground">Expected output</dt>
          <dd>
            <span className="mr-2 rounded-full border border-dashed px-2 py-0.5 text-xs text-muted-foreground">expected · not computed yet</span>
            <span data-testid="expected-output"><Expected stage={stage} form={form} validation={validation} /></span>
          </dd>
        </dl>
        {review && (
          <p role="status" className="mt-3 flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-sm">
            <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden="true" />
            <span>An earlier step changed. Check these settings and continue.</span>
          </p>
        )}
        {stageErrors.length > 0 && (
          <ul role="alert" className="reason mt-3 list-disc space-y-0.5 rounded-lg border border-destructive/30 bg-destructive/5 py-2 pl-8 pr-3 text-sm text-destructive">
            {stageErrors.map((message) => <li key={message}>{message}</li>)}
          </ul>
        )}
      </section>
      {children}
      <div className="flex flex-wrap items-center justify-between gap-3">
        {onBack ? <Button variant="outline" className="press" onClick={onBack}><ArrowLeft className="size-4" aria-hidden="true" />Back</Button> : <span />}
        {onContinue && (
          <div className="flex flex-wrap items-center justify-end gap-3">
            {continueBlockers.length > 0 && (
              <p id="continue-blocked" className="reason text-sm text-destructive">Continue is disabled: {continueBlockers[0]}</p>
            )}
            <Button className="press" onClick={onContinue} disabled={continueBlockers.length > 0}
              aria-describedby={continueBlockers.length ? "continue-blocked" : undefined}>
              {continueLabel ?? "Continue"}<ArrowRight className="size-4" aria-hidden="true" />
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}

export function ExperimentSummary({ form, validation, errors, wizard, onOpen, onStartOver, className }: {
  form: FormState; validation: DatasetValidation | null; errors: FieldErrors; wizard: WizardState;
  onOpen: (stage: Stage) => void; onStartOver: () => void; className?: string;
}) {
  // Below the xl breakpoint the summary sits above the stage, folded to one line until opened.
  const [open, setOpen] = useState(false);
  const runs = summaryItems(form, validation).find(([s]) => s === "review")?.[2];
  return (
    <section aria-labelledby="summary-title" className={cn("rounded-xl border bg-card p-4 text-sm shadow-xs", className)}>
      <div className="flex items-center justify-between gap-2 xl:mb-2">
        <h2 id="summary-title" className="font-semibold">Experiment summary</h2>
        <span className="flex items-center gap-1">
          <Button variant="ghost" size="sm" className="press h-7 text-xs xl:hidden" aria-expanded={open} aria-controls="summary-list"
            onClick={() => setOpen((v) => !v)}>
            {open ? "Hide" : `Show (${runs} run${runs === "1" ? "" : "s"})`}
          </Button>
          <Button variant="ghost" size="sm" className="press -mr-2 h-7 text-xs text-muted-foreground" onClick={onStartOver}>
            <RotateCcw className="size-3.5" aria-hidden="true" />Start over
          </Button>
        </span>
      </div>
      <dl id="summary-list" className={cn("space-y-2", open ? "mt-2" : "hidden xl:block")}>
        {summaryItems(form, validation).map(([stage, label, value]) => {
          const status = stageStatus(stage, form, errors, wizard, false);
          return (
            <div key={stage}>
              <dt className="flex items-center gap-1.5 text-xs text-muted-foreground">
                {label}
                {status === "needs_review" && <span className="text-warning">· needs review</span>}
                {status === "error" && <span className="text-destructive">· has a problem</span>}
              </dt>
              <dd>
                {canOpen(stage, form, wizard)
                  ? <button type="button" className="press text-left hover:underline" onClick={() => onOpen(stage)}>
                      {stage === "clustering" ? `${form.nSamples} samples (seed ${form.subsetSeed})` : value}</button>
                  : <span className="text-muted-foreground">{stage === "clustering" ? `${form.nSamples} samples (seed ${form.subsetSeed})` : value}</span>}
                {stage === "clustering" && (
                  <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-muted-foreground">
                    {(methodLines(form).length ? methodLines(form) : ["no method selected"]).map((line) => <li key={line}>{line}</li>)}
                  </ul>
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    </section>
  );
}

/** Each run the submission will queue, in words. */
function plannedRuns(form: FormState, allFeatures: string[]): string[] {
  const labels = serializeForm(form, allFeatures).methods.map((m) => {
    if (m.method !== "qaoa") return METHOD_LABELS[m.method] ?? m.method;
    const noise = !m.noise ? "ideal" : m.noise.gate && m.noise.readout ? "gate_readout" : m.noise.gate ? "gate" : "readout";
    const optimizer = String(m.optimizer?.method ?? "");
    const angles = m.parameters ? "frozen angles" : `${OPTIMIZER_LABELS[optimizer] ?? optimizer} optimizer`;
    return `QAOA · ${angles} · ${NOISE_LABELS[noise as keyof typeof NOISE_LABELS]}`;
  });
  // #78: the server runs each entry on both representations, classical first.
  return form.reduction === "compare_pca"
    ? ["Classical PCA", "Quantum-assisted PCA"].flatMap((branch) => labels.map((label) => `${branch} → ${label}`))
    : labels;
}

export function ReviewStage({ form, validation, errors, wizard, allFeatures, capabilities, submitting, submitError, onChange, onSubmit, onOpen }: {
  form: FormState; validation: DatasetValidation | null; errors: FieldErrors; wizard: WizardState; allFeatures: string[];
  capabilities: Parameters<typeof RunBar>[0]["capabilities"]; submitting: boolean; submitError: string | null;
  onChange: (next: FormState) => void; onSubmit: () => void; onOpen: (stage: Stage) => void;
}) {
  const stages = STAGES.slice(0, 4);
  const flagged = stages.filter((s) => needsReview(s, form, wizard));
  const blockers: FieldErrors = { ...errors };
  if (flagged.length) blockers.review = `Review ${flagged.map((s) => STAGE_LABELS[s]).join(", ")}: an earlier stage changed after you confirmed ${flagged.length === 1 ? "it" : "them"}.`;
  const valid = Object.keys(blockers).length === 0;
  const runs = useMemo(() => plannedRuns(form, allFeatures), [form, allFeatures]);
  const items = summaryItems(form, validation);
  return (
    <form onSubmit={(e) => { e.preventDefault(); if (valid && !submitting) onSubmit(); }} className="space-y-5">
      <Section title="Configuration" id="review-config-title" description="Everything this experiment will run with. Edit any stage; the review updates.">
        <ol className="divide-y">
          {stages.map((stage, i) => {
            const status = stageStatus(stage, form, errors, wizard, false);
            const value = items.find(([s]) => s === stage)?.[2];
            return (
              <li key={stage} className="grid gap-2 py-3 first:pt-0 last:pb-0 md:grid-cols-[10rem_1fr_auto] md:items-start">
                <div className="flex items-center gap-2 font-medium"><StatusIcon status={status} index={i} />{STAGE_LABELS[stage]}</div>
                <div className="min-w-0 text-sm">
                  {stage !== "clustering" && <p>{value}</p>}
                  <div className="text-muted-foreground"><span className="sr-only">Expected output: </span>{stage !== "clustering" && "→ "}<Expected stage={stage} form={form} validation={validation} /></div>
                  {status === "needs_review" && <p className="text-warning">Needs review: an earlier stage changed after it was confirmed.</p>}
                  {errorsFor(stage, errors).map((m) => <p key={m} className="reason text-destructive">{m}</p>)}
                </div>
                <Button type="button" variant="outline" size="sm" className="press justify-self-start" onClick={() => onOpen(stage)}>
                  <Pencil className="size-3.5" aria-hidden="true" />Edit<span className="sr-only"> {STAGE_LABELS[stage]}</span>
                </Button>
              </li>
            );
          })}
        </ol>
      </Section>
      <Section title={`Runs to queue (${runs.length})`} id="review-runs-title"
        description="Every run uses the same subset, seed and representation, so the results can be compared side by side.">
        <ol className="grid gap-1.5 sm:grid-cols-2">
          {runs.map((label, i) => (
            <li key={i} className="flex items-center gap-2 rounded-md bg-muted/50 px-3 py-1.5 text-sm">
              <CircleDot className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />{label}
            </li>
          ))}
        </ol>
      </Section>
      <RunBar form={form} errors={blockers} capabilities={capabilities} submitting={submitting} submitError={submitError} onChange={onChange} />
    </form>
  );
}

/** One experiment's runs, grouped: progress while running, then the comparison first and each run on request. */
export function ExperimentResults({ api, comparisonId, pollIntervalMs, changedSince, onEdit }: {
  api: ApiClient; comparisonId: string; pollIntervalMs: number; changedSince?: boolean; onEdit?: () => void;
}) {
  const [finished, setFinished] = useState<string[] | null>(null);
  const [detail, setDetail] = useState<string[] | null>(null);
  useEffect(() => { setFinished(null); setDetail(null); }, [comparisonId]);

  const diagnosticsOnly = (ids: string[] | null) => !!ids && ids.length > 0 && ids.every((id) => id.startsWith("zne-"));
  if (detail && diagnosticsOnly(detail)) {
    return (
      <div className="space-y-5">
        <Button variant="ghost" size="sm" className="press -ml-2 text-muted-foreground" onClick={() => setDetail(null)}>
          <ArrowLeft className="size-4" aria-hidden="true" />Back
        </Button>
        {detail.map((id) => <DiagnosticProgress key={id} api={api} diagnosticId={id} />)}
      </div>
    );
  }
  if (detail) {
    return <ResultsScreen api={api} runIds={detail} onOpen={setDetail} backLabel="Back to the comparison" onBack={() => setDetail(null)} />;
  }
  return (
    <div className="space-y-5">
      {changedSince && (
        <p role="status" className="flex flex-wrap items-center gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-sm">
          <TriangleAlert className="size-4 shrink-0 text-warning" aria-hidden="true" />
          <span className="flex-1">You have changed settings since this run; the results are unchanged.</span>
          {onEdit && <Button variant="outline" size="sm" className="press" onClick={onEdit}>Go to Review &amp; run</Button>}
        </p>
      )}
      {finished && diagnosticsOnly(finished) && finished.map((id) => <DiagnosticProgress key={id} api={api} diagnosticId={id} />)}
      {finished && finished.length > 0 && !diagnosticsOnly(finished) && <ResultsScreen api={api} runIds={finished} onOpen={setDetail} />}
      <RunsScreen api={api} comparisonId={comparisonId} pollIntervalMs={pollIntervalMs} onOpen={setDetail}
        onFinished={setFinished} showSaved={false} title="Runs in this experiment" />
    </div>
  );
}
