import { useState } from "react";
import { Atom, Gauge, Network, Sparkles } from "lucide-react";
import { NOISE_CONDITIONS, type ApiClient, type Capabilities, type MethodId, type NoiseCondition, type RunEnvelope } from "../api/types";
import { FieldError, NumberField, Section, inputClass } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { METHOD_LABELS, describeError } from "../state/format";
import {
  NOISE_LABELS, OPTIMIZER_LABELS, PRESETS, applyPreset, noiseSupported, qaoaMaxSamples, runCount, type Optimizer, type FieldErrors, type FormState, type PresetId,
} from "../state/form";

interface Props {
  api: ApiClient;
  capabilities: Capabilities | null;
  form: FormState;
  errors: FieldErrors;
  onChange: (next: FormState) => void;
}

type Group = "graph" | "kmeans" | "qaoa";
const PRESET_ICONS: Record<PresetId, typeof Atom> = { classical: Network, small_qaoa: Atom, noise_study: Gauge };
const NOISE_HELP: Record<NoiseCondition, string> = {
  ideal: "Statevector simulation, no noise",
  gate: "Depolarization after every executed gate",
  readout: "Measurement errors from IBM ibm_boston calibration",
  gate_and_readout: "Both models together",
};
const checkRow = "flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors has-[:checked]:border-primary has-[:checked]:bg-secondary/60 hover:bg-muted/60 has-[:disabled]:cursor-not-allowed has-[:disabled]:opacity-60";

export function ExperimentScreen({ api, capabilities, form, errors, onChange }: Props) {
  const methodOption = (id: MethodId) => capabilities?.options.find((o) => o.area === "method" && o.id === id);
  const set = <K extends keyof FormState>(key: K, value: FormState[K]) => onChange({ ...form, [key]: value });
  /** Setter for one field inside a settings group, e.g. setIn("qaoa", "p"). */
  const setIn = <G extends Group, K extends keyof FormState[G]>(group: G, key: K) =>
    (value: FormState[G][K]) => onChange({ ...form, [group]: { ...form[group], [key]: value } });
  const usesGraph = form.methods.spectral || form.methods.qaoa;
  const q = form.qaoa;
  const [lookup, setLookup] = useState<{ text: string; source?: RunEnvelope } | null>(null);
  const source = lookup?.source?.run_id === q.sourceRunId ? lookup?.source : undefined;
  const prior = source?.record;
  const priorGraph = prior?.configuration.graph as { kind?: string; sigma?: number | string; n_neighbors?: number; symmetrization?: string } | undefined;
  const priorQaoa = prior?.configuration.qaoa as { p?: number; penalty?: number } | undefined;
  const priorRepresentation = prior?.configuration.representation as { scaling?: string; pca_components?: number } | undefined;
  const fit = source?.representation_fit;
  const sourceFeatures = fit?.feature_order ?? prior?.dataset.features ?? prior?.dataset.feature_names;
  const differentFeatures = Array.isArray(sourceFeatures)
    && (sourceFeatures.length !== form.features.length || sourceFeatures.some((f) => !form.features.includes(f)));
  const differentReduction = fit
    ? (form.reduction !== "quantum_pca" && form.reduction !== "compare_pca")
      || fit.components !== form.pcaComponents || fit.fit_population?.scaling !== form.scaling
    : priorRepresentation?.scaling !== form.scaling
      || (priorRepresentation?.pca_components ?? null) !== (form.reduction === "pca" ? form.pcaComponents : null);
  const sigma = form.graph.sigmaMode === "median" ? "median_pairwise_distance" : form.graph.sigma;
  const differentGraph = priorGraph?.kind !== form.graph.kind || priorGraph.sigma !== sigma
    || (form.graph.kind === "knn_rbf" && (priorGraph.n_neighbors !== form.graph.nNeighbors || priorGraph.symmetrization !== form.graph.symmetrization));
  const mismatch = prior && (prior.dataset.id !== form.datasetId || prior.dataset.selection?.n_samples !== form.nSamples
    || prior.dataset.selection?.seed !== form.subsetSeed || priorQaoa?.p !== q.p || priorQaoa.penalty !== q.penalty
    || differentFeatures || differentReduction || differentGraph);

  /** Copy the angles of the most recent optimized, ideal QAOA run (for frozen-angle noise runs). */
  const useLatestAngles = async () => {
    setLookup({ text: "Looking for an optimized QAOA run…" });
    try {
      for (const row of (await api.listRuns()).filter((r) => r.method === "qaoa" && r.status === "completed")) {
        const run = await api.getRun(row.run_id);
        const angles = run.record.outputs.qaoa?.parameters;
        if (run.record.configuration.parameters?.mode === "optimized" && !run.record.configuration.execution?.noise
            && angles?.length && angles.length % 2 === 0 && angles.every(Number.isFinite)) {
          onChange({ ...form, qaoa: { ...q, p: angles.length / 2, angles: "frozen", frozenAngles: [...angles], sourceRunId: run.run_id } });
          // Angles are tuned to one problem: say which subset they came from, and warn on a mismatch.
          const selection = run.record.dataset.selection;
          const trained = selection ? `${selection.n_samples} samples, subset seed ${selection.seed}` : "an unrecorded subset";
          const optimizer = run.record.configuration.optimizer?.method;
          const trainingMethod = optimizer ? `${OPTIMIZER_LABELS[optimizer] ?? optimizer} on` : "optimized on";
          setLookup({
            text: `Copied ${angles.length} angles from ${run.run_id.slice(0, 16)}… (${trainingMethod} ${trained}).`,
            source: run,
          });
          return;
        }
      }
      setLookup({ text: "No optimized ideal QAOA run found; run one first or enter angles." });
    } catch (error) {
      setLookup({ text: describeError(error) });
    }
  };

  const setFrozen = (i: number, v: number) => {
    const next = Array.from({ length: 2 * q.p }, (_, k) => q.frozenAngles[k] ?? Number.NaN);
    next[i] = v;
    setIn("qaoa", "frozenAngles")(next);
  };

  return (
    <div className="space-y-5">
      <Section title="Preset" id="preset-title" description="Start from a prepared setup, then adjust anything below.">
        <div className="grid gap-3 md:grid-cols-3">
          {(Object.keys(PRESETS) as PresetId[]).map((id) => {
            const Icon = PRESET_ICONS[id];
            return (
              <button key={id} type="button" onClick={() => onChange(applyPreset(form, id, capabilities))}
                className="press flex items-start gap-3 rounded-lg border p-4 text-left hover:border-primary/50 hover:bg-muted/50">
                <span className="grid size-9 shrink-0 place-items-center rounded-md bg-secondary text-secondary-foreground"><Icon className="size-4" aria-hidden="true" /></span>
                <span><strong className="block text-sm">{PRESETS[id].label}</strong><span className="text-sm text-muted-foreground">{PRESETS[id].description}</span></span>
              </button>
            );
          })}
        </div>
      </Section>

      <Section title="Experiment" id="experiment-title">
        <div className="grid gap-6 lg:grid-cols-2">
          <fieldset className="space-y-3">
            <legend className="mb-1 text-sm font-medium">Subset (random rows, chosen without labels)</legend>
            <div className="flex flex-wrap gap-3">
              <NumberField label="Samples" value={form.nSamples} onChange={(v) => set("nSamples", v)} error={errors.nSamples} min={2} />
              <NumberField label="Seed" value={form.subsetSeed} onChange={(v) => set("subsetSeed", v)} error={errors.subsetSeed} min={0} />
            </div>
            {(form.reduction === "quantum_pca" || form.reduction === "compare_pca") && (
              <p className="rounded-md bg-secondary/60 px-3 py-2 text-sm text-secondary-foreground">
                {form.reduction === "compare_pca" ? "Classical and quantum-assisted PCA" : "Quantum-assisted PCA"}: {form.pcaComponents} dimensions
                fitted on the <strong>full dataset</strong> (simulated);
                the methods cluster <strong>these {Number.isFinite(form.nSamples) ? form.nSamples : "?"} samples</strong>
                {form.reduction === "compare_pca" ? ", the same ones on both representations" : ""}.
              </p>
            )}
          </fieldset>
          <fieldset className="space-y-2">
            <legend className="mb-1 text-sm font-medium">Methods</legend>
            {(["kmeans", "spectral", "qaoa"] as MethodId[]).map((id) => {
              const option = methodOption(id);
              const supported = option?.status === "supported";
              const checked = form.methods[id];
              return (
                <label key={id} className={checkRow}>
                  {/* An unsupported method can always be unticked, never ticked. */}
                  <input type="checkbox" className="mt-1 size-4 accent-primary" checked={checked} disabled={!supported && !checked}
                    onChange={(e) => set("methods", { ...form.methods, [id]: e.target.checked })} />
                  <span className="text-sm">
                    <span className="font-medium">{METHOD_LABELS[id]}</span>
                    {id === "qaoa" && (
                      <>
                        <span className="text-muted-foreground"> (simulation, one qubit per sample)</span>
                        <span className={cn("block text-xs", checked && form.nSamples > qaoaMaxSamples(capabilities) ? "text-destructive" : "text-muted-foreground")}>
                          Up to {qaoaMaxSamples(capabilities)} samples; noise conditions up to 8.
                          {checked && form.nSamples > qaoaMaxSamples(capabilities) ? ` Your subset has ${form.nSamples}.` : ""}
                        </span>
                      </>
                    )}
                    {!supported && <span className="text-muted-foreground"> — {option?.reason ?? "not available"}</span>}
                  </span>
                </label>
              );
            })}
            <FieldError id="methods-error" message={errors.methods} />
          </fieldset>
        </div>
        <fieldset className="mt-5 space-y-2">
          <legend className="mb-1 text-sm font-medium">Evaluation (diagnoses are used only after clustering)</legend>
          <div className="flex flex-wrap gap-x-6 gap-y-2">
            {(["silhouette", "ari"] as const).map((m) => (
              <label key={m} className="flex cursor-pointer items-center gap-2 text-sm">
                <input type="checkbox" className="size-4 accent-primary" checked={form.metrics[m]} onChange={(e) => set("metrics", { ...form.metrics, [m]: e.target.checked })} />
                {m === "ari" ? "ARI against reference diagnoses" : "Silhouette (shared scaled original space)"}
              </label>
            ))}
          </div>
          <FieldError id="metrics-error" message={errors.metrics} />
        </fieldset>
      </Section>

      {form.methods.qaoa && (
        <Section title="QAOA condition" id="qaoa-title" description="Choose one. To compare against noise-free results, use the ZNE tab of a finished run.">
          <fieldset className="grid gap-2 sm:grid-cols-2">
            <legend className="sr-only">Noise condition</legend>
            {NOISE_CONDITIONS.map((c) => {
              const supported = noiseSupported(capabilities, c);
              return (
                <label key={c} className={checkRow}>
                  <input type="radio" name="qaoa-condition" className="mt-1 size-4 accent-primary" checked={q.conditions[c]} disabled={!supported && !q.conditions[c]}
                    onChange={() => setIn("qaoa", "conditions")({ ideal: false, gate: false, readout: false, gate_and_readout: false, [c]: true })} />
                  <span className="text-sm"><span className="block font-medium">{NOISE_LABELS[c]}</span>
                    <span className="text-muted-foreground">{supported ? NOISE_HELP[c] : "not available on this server"}</span></span>
                </label>
              );
            })}
          </fieldset>
          <FieldError id="conditions-error" message={errors.qaoaConditions} />

          <fieldset className="mt-5 min-w-0 space-y-2">
            <legend className="mb-1 text-sm font-medium">Angles</legend>
            <div className="flex flex-wrap gap-2">
              {([["optimize", "Optimize"], ["frozen", "Frozen angles"]] as const).map(([value, label]) => (
                <label key={value} className={cn(checkRow, "py-2")}>
                  <input type="radio" name="angles" className="mt-0.5 size-4 accent-primary" checked={q.angles === value} onChange={() => setIn("qaoa", "angles")(value)} />
                  <span className="text-sm font-medium">{label}</span>
                </label>
              ))}
            </div>
            <FieldError id="angles-error" message={errors.qaoaAngles} />
            {q.angles === "optimize" && (
              <fieldset className="space-y-2 rounded-lg bg-muted/50 p-3">
                <legend className="sr-only">Optimizers</legend>
                <p className="text-sm font-medium">Optimizers <span className="font-normal text-muted-foreground">(one run each, compared side by side)</span></p>
                <div className="flex flex-wrap gap-2">
                  {(methodOption("qaoa")?.optimizers ?? ["cobyla"]).map((o) => (
                    <label key={o} className={cn(checkRow, "py-2")}>
                      <input type="checkbox" className="mt-0.5 size-4 accent-primary" checked={q.optimizers.includes(o as Optimizer)}
                        onChange={(e) => setIn("qaoa", "optimizers")(e.target.checked
                          ? [...q.optimizers, o as Optimizer] : q.optimizers.filter((x) => x !== o))} />
                      <span className="text-sm font-medium">{OPTIMIZER_LABELS[o] ?? o}</span>
                    </label>
                  ))}
                </div>
                <FieldError id="optimizers-error" message={errors.qaoaOptimizers} />
              </fieldset>
            )}
            {q.angles === "frozen" && (
              <div className="space-y-3 rounded-lg bg-muted/50 p-3">
                <div className="flex flex-wrap items-center gap-3">
                  <Button type="button" variant="outline" size="sm" className="press h-auto min-h-8 whitespace-normal py-1.5 text-left" onClick={() => void useLatestAngles()}>
                    <Sparkles className="size-4" aria-hidden="true" />Use angles from the latest optimized QAOA run
                  </Button>
                  {lookup && (!lookup.source || source) && (
                    <span role="status" className="reason text-sm text-muted-foreground">{lookup.text}
                      {mismatch && <span className="block text-warning">The source and current settings differ. These angles were tuned for a different problem.</span>}</span>
                  )}
                </div>
                <div className="flex flex-wrap gap-3">
                  {Array.from({ length: 2 * q.p }, (_, i) => (
                    <NumberField key={i} label={`${i % 2 === 0 ? "γ" : "β"}${Math.floor(i / 2)}`} step="any" className="max-w-56"
                      value={q.frozenAngles[i] ?? Number.NaN} onChange={(v) => setFrozen(i, v)} />
                  ))}
                </div>
                <FieldError id="frozen-error" message={errors.qaoaFrozen} />
                <label className="flex max-w-xl flex-col gap-1.5 text-sm font-medium">
                  Source run (provenance, optional)
                  <input type="text" className={cn(inputClass, "font-mono")} value={q.sourceRunId} placeholder="run-…"
                    onChange={(e) => setIn("qaoa", "sourceRunId")(e.target.value)} autoCapitalize="none" autoCorrect="off" spellCheck={false} />
                </label>
              </div>
            )}
          </fieldset>
        </Section>
      )}

      <details className="group rounded-xl border bg-card p-5 shadow-xs">
        <summary className="cursor-pointer text-base font-semibold tracking-tight">Advanced settings</summary>
        <div className="mt-4 space-y-5">
          {usesGraph && (
            <fieldset className="space-y-3">
              <legend className="mb-1 text-sm font-medium">Similarity graph (spectral and QAOA)</legend>
              <div className="flex flex-wrap gap-3">
                <label className="flex min-w-36 flex-1 flex-col gap-1.5 text-sm font-medium">Kind
                  <select className={inputClass} value={form.graph.kind} onChange={(e) => setIn("graph", "kind")(e.target.value as FormState["graph"]["kind"])}>
                    <option value="full_rbf">Full RBF</option><option value="knn_rbf">k-NN RBF</option>
                  </select>
                </label>
                <label className="flex min-w-36 flex-1 flex-col gap-1.5 text-sm font-medium">σ
                  <select className={inputClass} value={form.graph.sigmaMode} onChange={(e) => setIn("graph", "sigmaMode")(e.target.value as "median" | "fixed")}>
                    <option value="median">Median pairwise distance</option><option value="fixed">Fixed value</option>
                  </select>
                </label>
                {form.graph.sigmaMode === "fixed" && (
                  <NumberField label="σ value" step={0.1} value={form.graph.sigma} error={errors.sigma} onChange={setIn("graph", "sigma")} />
                )}
                {form.graph.kind === "knn_rbf" && (
                  <>
                    <NumberField label="Neighbours" value={form.graph.nNeighbors} error={errors.nNeighbors} min={1} onChange={setIn("graph", "nNeighbors")} />
                    <label className="flex min-w-36 flex-1 flex-col gap-1.5 text-sm font-medium">Symmetrize
                      <select className={inputClass} value={form.graph.symmetrization} onChange={(e) => setIn("graph", "symmetrization")(e.target.value as "union" | "mutual")}>
                        <option value="union">union (either chose the other)</option><option value="mutual">mutual (both chose each other)</option>
                      </select>
                    </label>
                  </>
                )}
              </div>
            </fieldset>
          )}
          {form.methods.kmeans && (
            <fieldset className="space-y-3">
              <legend className="mb-1 text-sm font-medium">K-Means</legend>
              <div className="flex flex-wrap gap-3">
                <NumberField label="Starts" value={form.kmeans.nInit} error={errors.kmeansNInit} min={1} onChange={setIn("kmeans", "nInit")} />
                <NumberField label="K-Means seed" value={form.kmeans.randomState} error={errors.kmeansRandomState} min={0} onChange={setIn("kmeans", "randomState")} />
              </div>
            </fieldset>
          )}
          {form.methods.qaoa && (
            <fieldset className="space-y-3">
              <legend className="mb-1 text-sm font-medium">QAOA</legend>
              <div className="flex flex-wrap gap-3">
                <NumberField label="Depth p" value={q.p} error={errors.qaoaP} min={1} onChange={setIn("qaoa", "p")} />
                <NumberField label="Penalty λ" step={0.1} value={q.penalty} error={errors.qaoaPenalty} min={0} onChange={setIn("qaoa", "penalty")} />
                <NumberField label="Final shots" value={q.finalShots} error={errors.qaoaFinalShots} min={1} onChange={setIn("qaoa", "finalShots")} />
              </div>
              {q.angles === "optimize" && (
                <div className="flex flex-wrap gap-3">
                  <NumberField label="Training shots (0 = exact)" value={q.optimizationShots} error={errors.qaoaOptimizationShots} min={0} onChange={setIn("qaoa", "optimizationShots")} />
                  <NumberField label="Budget (evaluations)" value={q.maxEvaluations} error={errors.qaoaBudget} min={1} onChange={setIn("qaoa", "maxEvaluations")} />
                  <NumberField label="Starting angle" step={0.1} value={q.initialAngle} error={errors.qaoaInitial} onChange={setIn("qaoa", "initialAngle")} />
                </div>
              )}
            </fieldset>
          )}
        </div>
      </details>

      {/noise supports up to/i.test(errors.nSamples ?? "") && (
        <div className="flex flex-wrap items-center gap-3 rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm">
          <p className="reason flex-1 text-destructive">{errors.nSamples}</p>
          <Button type="button" variant="outline" size="sm" className="press"
            onClick={() => onChange(applyPreset(form, "noise_study", capabilities))}>
            <Gauge className="size-4" aria-hidden="true" />Use the Noise study preset (8 samples)
          </Button>
        </div>
      )}
    </div>
  );
}

/** Why Run is disabled (exact messages), the noise-limit shortcut, and the Run button. */
export function RunBar({ form, errors, capabilities, submitting, submitError, onChange }: {
  form: FormState; errors: FieldErrors; capabilities: Capabilities | null; submitting: boolean; submitError: string | null;
  onChange: (next: FormState) => void;
}) {
  const count = runCount(form);
  const valid = Object.keys(errors).length === 0;
  const blockers = [...new Set(Object.values(errors).filter(Boolean) as string[])];
  const noiseLimitBlocks = /noise supports up to/i.test(errors.nSamples ?? "");
  return (
    <div className="flex flex-wrap items-center justify-end gap-3 rounded-xl border bg-card p-3 shadow-sm">
      {submitError && <p role="alert" className="reason mr-auto text-sm text-destructive">Submission failed: {submitError}</p>}
      {!valid && (
        <div id="run-blocked" className="mr-auto min-w-0 space-y-1 text-sm">
          <p className="font-medium text-destructive">Run is disabled:</p>
          <ul className="reason list-disc space-y-0.5 pl-5 text-destructive">
            {blockers.slice(0, 3).map((message) => <li key={message}>{message}</li>)}
            {blockers.length > 3 && <li className="list-none text-muted-foreground">and {blockers.length - 3} more, shown next to their settings</li>}
          </ul>
          {noiseLimitBlocks && (
            <Button type="button" variant="outline" size="sm" className="press mt-1"
              onClick={() => onChange(applyPreset(form, "noise_study", capabilities))}>
              <Gauge className="size-4" aria-hidden="true" />Use the Noise study preset (8 samples)
            </Button>
          )}
        </div>
      )}
      <Button type="submit" className="press" disabled={!valid || submitting} aria-describedby={!valid ? "run-blocked" : undefined}>
        {submitting ? "Submitting…" : `Run ${count} experiment${count === 1 ? "" : "s"}`}
      </Button>
    </div>
  );
}
