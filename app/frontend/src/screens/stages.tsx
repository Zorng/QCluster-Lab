// The configurable stages of the experiment pipeline that were the Features screen: feature choice
// (Data), scaling (Preprocessing) and reduction (Representation). Navigation lives in the wizard.
import type { Capabilities, DatasetValidation } from "../api/types";
import { FieldError, NumberField, Section, inputClass } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { humanReason } from "../state/format";
import { MAX_COMPARE_RUNS, runCount, usesQuantumPreset, type FieldErrors, type FormState } from "../state/form";

interface StageProps {
  validation: DatasetValidation;
  capabilities: Capabilities | null;
  form: FormState;
  errors: FieldErrors;
  onChange: (next: FormState) => void;
}

const GROUP_NAMES: Record<string, string> = { mean: "Mean", se: "Standard error", worst: "Worst" };
const radioRow = "flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors has-[:checked]:border-primary has-[:checked]:bg-secondary/60 hover:bg-muted/60";

export function FeatureSelection({ validation, form, errors, onChange }: StageProps) {
  const all = validation.features.map((f) => f.name);
  const groups = [...new Set(validation.features.map((f) => f.group))];
  const toggle = (name: string, on: boolean) =>
    onChange({ ...form, features: on ? all.filter((f) => f === name || form.features.includes(f)) : form.features.filter((f) => f !== name) });
  return (
    <Section title={`Features (${form.features.length} of ${all.length} selected)`} id="features-title"
      description={`“${validation.reference?.name}” is not listed: it is reference data for evaluation only.`}
      actions={
        <div className="flex gap-2">
          <Button variant="outline" size="sm" className="press" onClick={() => onChange({ ...form, features: [...all] })}>Select all</Button>
          <Button variant="outline" size="sm" className="press" onClick={() => onChange({ ...form, features: [] })}>Clear</Button>
        </div>
      }>
      <div className="grid gap-4 lg:grid-cols-3">
        {groups.map((group) => (
          <fieldset key={group} className="rounded-lg border p-3">
            <legend className="px-1 text-sm font-medium">{GROUP_NAMES[group] ?? group}</legend>
            <div className="grid grid-cols-2 gap-x-3 gap-y-1.5 lg:grid-cols-1 xl:grid-cols-2">
              {validation.features.filter((f) => f.group === group).map((f) => (
                <label key={f.name} className="flex cursor-pointer items-center gap-2 text-sm">
                  <input type="checkbox" className="size-4 accent-primary" checked={form.features.includes(f.name)}
                    onChange={(e) => toggle(f.name, e.target.checked)} />
                  {humanReason(f.name.replace(`${group}_`, ""))}
                </label>
              ))}
            </div>
          </fieldset>
        ))}
      </div>
      <FieldError id="features-error" message={errors.features} />
    </Section>
  );
}

export function ScalingStage({ form, onChange }: StageProps) {
  return (
    <Section title="Scaling" id="scaling-title" description="Fitted without labels. The scoring space for Silhouette is a separate z-score fit on all rows.">
      <fieldset className="grid gap-2 sm:grid-cols-2">
        <legend className="sr-only">Scaling</legend>
        {(["zscore", "range"] as const).map((s) => (
          <label key={s} className={radioRow}>
            <input type="radio" name="scaling" className="mt-1 size-4 accent-primary" checked={form.scaling === s} onChange={() => onChange({ ...form, scaling: s })} />
            <span className="text-sm">{s === "zscore" ? "z-score (mean 0, standard deviation 1)" : "range (centered, divided by max − min)"}</span>
          </label>
        ))}
      </fieldset>
    </Section>
  );
}

export function RepresentationStage({ validation, capabilities, form, errors, onChange }: StageProps) {
  const all = validation.features.map((f) => f.name);
  const qpca = capabilities?.options.find((o) => o.id === "quantum_pca");
  const qpcaSupported = qpca?.status === "supported";
  const preset = qpca?.preset;
  return (
    <Section title="Representation" id="representation-title" description="What the clustering methods see: the scaled features, or a reduced representation of them.">
      <fieldset className="space-y-2">
        <legend className="sr-only">Reduction</legend>
        <label className={radioRow}>
          <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === "none"} onChange={() => onChange({ ...form, reduction: "none" })} />
          <span className="text-sm"><span className="block font-medium">None</span><span className="text-muted-foreground">Cluster the scaled features directly.</span></span>
        </label>
        <label className={radioRow}>
          <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === "pca"} onChange={() => onChange({ ...form, reduction: "pca" })} />
          <span className="text-sm"><span className="block font-medium">Classical PCA</span>
            <span className="text-muted-foreground">Fitted on the clustered subset (its size is set in Clustering).</span></span>
        </label>
        {form.reduction === "pca" && (
          <NumberField label="Components" value={form.pcaComponents} min={1} error={errors.pcaComponents} className="max-w-48"
            onChange={(v) => onChange({ ...form, pcaComponents: v })} />
        )}
        {qpcaSupported ? (
          <label className={radioRow}>
            <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === "quantum_pca"}
              aria-describedby="qpca-reason"
              onChange={() => onChange({ ...form, reduction: "quantum_pca",
                pcaComponents: preset?.components.includes(form.pcaComponents) ? form.pcaComponents : preset?.components[0] ?? 2 })} />
            <span className="text-sm">
              <span className="flex flex-wrap items-center gap-2 font-medium">Quantum-assisted PCA
                <span className="rounded-full bg-secondary px-2 py-0.5 text-xs text-secondary-foreground">measured · simulated</span></span>
              <span className="text-muted-foreground" id="qpca-reason">Fits a measured subspace on the full dataset, then the methods cluster your subset.</span>
            </span>
          </label>
        ) : (
          <label className={cn(radioRow, "cursor-not-allowed opacity-60 hover:bg-transparent")}>
            <input type="radio" name="reduction" disabled aria-describedby="qpca-reason" className="mt-1 size-4" />
            <span className="text-sm">
              <span className="flex items-center gap-2 font-medium">Quantum-assisted PCA
                <span className="rounded-full bg-muted px-2 py-0.5 text-xs text-muted-foreground">{qpca?.status === "study_only" ? "saved study only" : "not available"}</span></span>
              <span className="text-muted-foreground" id="qpca-reason">{qpca?.reason ?? "Not available on this server."}</span>
            </span>
          </label>
        )}
        {qpcaSupported && (
          <label className={radioRow}>
            <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === "compare_pca"}
              aria-describedby="compare-reason"
              onChange={() => onChange({ ...form, reduction: "compare_pca",
                pcaComponents: preset?.components.includes(form.pcaComponents) ? form.pcaComponents : preset?.components[0] ?? 2 })} />
            <span className="text-sm">
              <span className="flex flex-wrap items-center gap-2 font-medium">Compare classical and quantum-assisted PCA
                <span className="rounded-full bg-secondary px-2 py-0.5 text-xs text-secondary-foreground">paired · simulated</span></span>
              <span className="text-muted-foreground" id="compare-reason">Fits both on the same full dataset and runs every method on each, so only the representation differs.</span>
            </span>
          </label>
        )}
        {usesQuantumPreset(form) && (
          <div className="space-y-3 rounded-lg bg-muted/50 p-3 text-sm">
            <div className="flex flex-wrap gap-3">
              <label className="flex min-w-36 flex-col gap-1.5 font-medium">Retained dimensions
                <select className={inputClass} value={form.pcaComponents} aria-invalid={!!errors.pcaComponents}
                  onChange={(e) => onChange({ ...form, pcaComponents: Number(e.target.value) })}>
                  {(preset?.components ?? [2, 4]).map((k) => <option key={k} value={k}>{k}</option>)}
                </select>
              </label>
              <NumberField label="Measurement seed" value={form.quantumSeed} min={0} error={errors.quantumSeed} className="max-w-48"
                onChange={(v) => onChange({ ...form, quantumSeed: v })} />
            </div>
            <FieldError id="qpca-components-error" message={errors.pcaComponents} />
            <FieldError id="qpca-error" message={errors.reduction} />
            <ul className="list-disc space-y-1 pl-5 text-muted-foreground">
              <li><strong className="text-foreground">Fitted on the full dataset:</strong> all {validation.n_rows ?? "WDBC"} samples × {all.length} features, z-score.
                The {form.pcaComponents} retained dimensions are what the methods see.</li>
              <li><strong className="text-foreground">Clustered on your subset:</strong> the samples you choose in Clustering (for example 8 for QAOA),
                not all {validation.n_rows ?? ""} samples.</li>
              {preset && <li>Simulated measurement with a fixed budget: {preset.phase_bits} phase bits, {preset.discovery_shots.toLocaleString("en-US")} discovery shots,
                {" "}{preset.tomography_shots_per_basis.toLocaleString("en-US")} shots × {preset.tomography_settings} tomography settings. Not hardware.</li>}
              <li>If the subspace cannot be resolved, the run fails with the reason; it never falls back to classical PCA.</li>
              {form.reduction === "compare_pca" && (
                <>
                  <li><strong className="text-foreground">Paired:</strong> classical PCA (covariance eigenvectors) is fitted on the same rows,
                    features, z-score transform and dimension. Every method runs on both, with the same samples, seeds, budgets and one
                    shared graph bandwidth: {runCount(form)} runs (at most {MAX_COMPARE_RUNS}).</li>
                  <li>Results compare the two subspaces (captured variance, basis-invariant agreement) and the clustering on each.
                    Measured axes are not ordered components, and simulated time is not a hardware speed-up.</li>
                </>
              )}
            </ul>
          </div>
        )}
      </fieldset>
    </Section>
  );
}
