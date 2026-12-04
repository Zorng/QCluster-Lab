// The guided experiment pipeline: Data → Preprocessing → Representation → Clustering → Review & run →
// Results. Each stage owns part of FormState; this module says which part, whether the stage is
// complete, what it is expected to produce, and when a stage must be reviewed because something
// upstream changed after it was confirmed. Pure functions: the UI keeps the state.
import type { DatasetValidation } from "../api/types";
import { METHOD_LABELS } from "./format";
import { NOISE_LABELS, OPTIMIZER_LABELS, runCount, selectedConditions, selectedOptimizers, type FieldErrors, type FormState } from "./form";

export const STAGES = ["data", "preprocessing", "representation", "clustering", "review", "results"] as const;
export type Stage = (typeof STAGES)[number];
export const STAGE_LABELS: Record<Stage, string> = {
  data: "Data", preprocessing: "Preprocessing", representation: "Representation", clustering: "Clustering",
  review: "Review & run", results: "Results",
};

/** The settings each configurable stage owns (its fingerprint). */
function stageSettings(stage: Stage, form: FormState): unknown {
  switch (stage) {
    case "data": return [form.datasetId, form.features];
    case "preprocessing": return [form.scaling];
    case "representation": return [form.reduction, form.pcaComponents, form.reduction === "quantum_pca" || form.reduction === "compare_pca" ? form.quantumSeed : null];
    case "clustering": return [form.nSamples, form.subsetSeed, form.methods, form.metrics, form.graph, form.kmeans, form.qaoa];
    default: return null;
  }
}

/** Everything upstream of a stage: what it was confirmed against. */
export function upstreamFingerprint(stage: Stage, form: FormState): string {
  const index = STAGES.indexOf(stage);
  return JSON.stringify(STAGES.slice(0, index).map((s) => stageSettings(s, form)));
}

/** A configuration's fingerprint, to tell whether results still match the settings shown. */
export function configFingerprint(form: FormState): string {
  return upstreamFingerprint("review", form);
}

/** Which validation errors belong to which stage. */
const ERROR_STAGE: Record<string, Stage> = {
  features: "data",
  reduction: "representation", pcaComponents: "representation", quantumSeed: "representation",
};
export function errorsFor(stage: Stage, errors: FieldErrors): string[] {
  return Object.entries(errors).filter(([key, value]) => value && (ERROR_STAGE[key] ?? "clustering") === stage)
    .map(([, value]) => value as string);
}

export type StageStatus = "complete" | "needs_review" | "error" | "current" | "upcoming";

export interface WizardState {
  current: Stage;
  /** Upstream fingerprint each stage was confirmed with (by Continue); absent = not confirmed yet. */
  confirmed: Partial<Record<Stage, string>>;
  /** Fingerprint of the configuration whose results are shown (set on submission). */
  submitted: string | null;
}

export const freshWizard = (): WizardState => ({ current: "data", confirmed: {}, submitted: null });

export function needsReview(stage: Stage, form: FormState, wizard: WizardState): boolean {
  const confirmed = wizard.confirmed[stage];
  return confirmed !== undefined && confirmed !== upstreamFingerprint(stage, form);
}

export function stageStatus(stage: Stage, form: FormState | null, errors: FieldErrors, wizard: WizardState, finished: boolean): StageStatus {
  if (stage === wizard.current) return "current";
  if (!form) return "upcoming";
  if (stage === "results") return wizard.submitted ? (finished ? "complete" : "upcoming") : "upcoming";
  if (wizard.confirmed[stage] === undefined) return "upcoming";
  if (errorsFor(stage, errors).length) return "error";
  if (needsReview(stage, form, wizard)) return "needs_review";
  return "complete";
}

/** A stage can be opened when it, or a later stage, was reached before (configured stages stay editable). */
export function canOpen(stage: Stage, form: FormState | null, wizard: WizardState): boolean {
  if (stage === "data") return true;
  if (!form) return false;
  if (stage === "results") return wizard.submitted !== null;
  const index = STAGES.indexOf(stage);
  return STAGES.slice(0, index).every((s) => wizard.confirmed[s] !== undefined);
}

const fmt = (n: number | null | undefined) => (n == null || !Number.isFinite(n) ? "?" : n.toLocaleString("en-US"));

/** What each stage is expected to produce, from the settings alone (nothing is computed here). */
export function expectedOutput(stage: Stage, form: FormState, validation: DatasetValidation | null): string {
  const rows = validation?.n_rows ?? null;
  const k = form.features.length;
  const quantum = form.reduction === "quantum_pca" || form.reduction === "compare_pca";
  switch (stage) {
    case "data":
      return `${fmt(rows)} samples × ${k} features (the diagnosis is kept for evaluation only)`;
    case "preprocessing":
      return quantum
        ? `${form.scaling === "zscore" ? "z-score" : "range"} scaling fitted on all ${fmt(rows)} samples (for quantum-assisted PCA)`
        : `${form.scaling === "zscore" ? "z-score" : "range"} scaling fitted on the ${fmt(form.nSamples)} clustered samples, without labels`;
    case "representation":
      if (form.reduction === "none") return `${fmt(form.nSamples)} samples × ${k} scaled features (no reduction)`;
      if (form.reduction === "compare_pca") return `${fmt(rows)} samples × ${k} features → ${form.pcaComponents} classical components AND ${form.pcaComponents} measured components (simulated), same population; the ${fmt(form.nSamples)} clustered samples' rows of each are used`;
      if (quantum) return `${fmt(rows)} samples × ${k} features → ${form.pcaComponents} measured components (simulated); the ${fmt(form.nSamples)} clustered samples' rows are used`;
      return `${fmt(form.nSamples)} samples × ${k} features → ${form.pcaComponents} retained components, fitted on the clustered subset`;
    case "clustering": {
      const count = runCount(form);
      return `${count} run${count === 1 ? "" : "s"} on the same ${fmt(form.nSamples)}-sample subset (seed ${fmt(form.subsetSeed)}): ${methodSummary(form)}`;
    }
    case "review":
      return "A queued comparison with one saved run record per run";
    case "results":
      return "Silhouette, ARI, cluster sizes, runtime and resources per run, compared side by side";
  }
}

/** One line per method, for bullet lists (a long joined line is hard to scan). */
export function methodLines(form: FormState): string[] {
  const parts: string[] = [];
  if (form.methods.kmeans) parts.push(METHOD_LABELS.kmeans);
  if (form.methods.spectral) parts.push(METHOD_LABELS.spectral);
  if (form.methods.qaoa) {
    const optimizers = selectedOptimizers(form).filter(Boolean).map((o) => OPTIMIZER_LABELS[o!] ?? o);
    const conditions = selectedConditions(form);
    const angles = form.qaoa.angles === "frozen" ? "frozen angles" : optimizers.join(" / ");
    const noise = conditions.length === 1 && conditions[0] === "ideal" ? "" : `; ${conditions.map((c) => NOISE_LABELS[c]).join(", ")}`;
    parts.push(`QAOA (${angles}${noise})`);
  }
  return form.reduction === "compare_pca" ? parts.map((p) => `${p}, on classical and quantum-assisted PCA`) : parts;
}

export function methodSummary(form: FormState): string {
  return methodLines(form).join(", ") || "no method selected";
}

/** The Clustering stage's expected output as a heading plus one bullet per method. */
export function clusteringOutline(form: FormState): { head: string; items: string[] } {
  const count = runCount(form);
  return { head: `${count} run${count === 1 ? "" : "s"} on the same ${fmt(form.nSamples)}-sample subset (seed ${fmt(form.subsetSeed)}):`,
           items: methodLines(form).length ? methodLines(form) : ["no method selected"] };
}

/** The compact summary shown beside every stage. */
export function summaryItems(form: FormState, validation: DatasetValidation | null): [Stage, string, string][] {
  const representation = form.reduction === "none" ? "None"
    : form.reduction === "pca" ? `Classical PCA, ${form.pcaComponents} components`
      : form.reduction === "compare_pca" ? `Classical vs quantum-assisted PCA, ${form.pcaComponents} components (seed ${form.quantumSeed})`
        : `Quantum-assisted PCA, ${form.pcaComponents} components (seed ${form.quantumSeed})`;
  return [
    ["data", "Data", `${form.datasetId.toUpperCase()} · ${form.features.length} features${validation?.n_rows ? ` · ${validation.n_rows} rows` : ""}`],
    ["preprocessing", "Preprocessing", form.scaling === "zscore" ? "z-score" : "range"],
    ["representation", "Representation", representation],
    ["clustering", "Clustering", `${fmt(form.nSamples)} samples (seed ${fmt(form.subsetSeed)}) · ${methodSummary(form)}`],
    ["review", "Runs", `${runCount(form)}`],
  ];
}
