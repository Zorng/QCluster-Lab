// The configurable stages of the experiment pipeline that were the Features screen: feature choice
// (Data), scaling (Preprocessing) and reduction (Representation). Navigation lives in the wizard.
import type { Capabilities, DatasetValidation } from "../api/types";
import { FieldError, NumberField, Section, inputClass } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { humanReason } from "../state/format";
import { MAX_COMPARE_RUNS, effectiveFeatureCount, pcaCapability, runCount, usesQuantumPreset, type FieldErrors, type FormState } from "../state/form";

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
      description="The diagnosis is not offered: it is the answer key, used only to score results afterwards."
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
  const totalFeatures = validation.features.length;
  const effective = effectiveFeatureCount(form, validation.checks?.zero_variance_features ?? []);
  const option = pcaCapability(form, totalFeatures, capabilities);
  const supported = option?.status === "supported";
  const preset = option?.preset;
  const named = option?.id === "quantum_pca_selected";
  const rows = validation.n_rows ?? 0;
  const components = (preset?.components ?? [2, 4]).filter((k) => !named || (k < effective && k < rows));
  const featureQubits = effective >= 2 ? Math.ceil(Math.log2(effective)) : null;
  const tomography = named ? (featureQubits === null ? null : 3 ** featureQubits) : preset?.tomography_settings;
  return (
    <Section title="Representation" id="representation-title">
      <fieldset className="space-y-2">
        <legend className="sr-only">Reduction</legend>
        <label className={radioRow}>
          <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === "none"} onChange={() => onChange({ ...form, reduction: "none" })} />
          <span className="text-sm font-medium">Scaled features</span>
        </label>
        <label className={radioRow}>
          <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === "pca"} onChange={() => onChange({ ...form, reduction: "pca" })} />
          <span className="text-sm"><span className="block font-medium">Classical PCA</span>
            <span className="text-muted-foreground">Fits the selected columns on the clustered subset.</span></span>
        </label>
        {form.reduction === "pca" && (
          <NumberField label="Components" value={form.pcaComponents} min={1} error={errors.pcaComponents} className="max-w-48"
            onChange={(v) => onChange({ ...form, pcaComponents: v })} />
        )}
        {([
          ["quantum_pca", "Quantum-assisted PCA"],
          ["compare_pca", "Compare classical and quantum-assisted PCA"],
        ] as const).map(([reduction, label]) => (reduction === "quantum_pca" || supported) && (
          <label key={reduction} className={cn(radioRow, !supported && "cursor-not-allowed opacity-60")}>
            <input type="radio" name="reduction" className="mt-1 size-4 accent-primary" checked={form.reduction === reduction}
              disabled={!supported} aria-describedby={!supported ? "qpca-reason" : undefined}
              onChange={() => onChange({ ...form, reduction,
                pcaComponents: components.includes(form.pcaComponents) ? form.pcaComponents : components[0] ?? 1 })} />
            <span className="text-sm font-medium">{label}</span>
          </label>
        ))}
        {!supported && <p className="text-sm text-muted-foreground" id="qpca-reason">{option?.reason ?? "Quantum-assisted PCA is unavailable."}</p>}
        {usesQuantumPreset(form) && (
          <div className="space-y-3 rounded-lg bg-muted/50 p-3 text-sm">
            <div className="flex flex-wrap gap-3">
              <label className="flex min-w-36 flex-col gap-1.5 font-medium">Retained dimensions
                <select className={inputClass} value={components.includes(form.pcaComponents) ? form.pcaComponents : ""}
                  aria-invalid={!!errors.pcaComponents} onChange={(e) => onChange({ ...form, pcaComponents: Number(e.target.value) })}>
                  {!components.includes(form.pcaComponents) && <option value="" disabled>Choose dimensions</option>}
                  {components.map((k) => <option key={k} value={k}>{k}</option>)}
                </select>
              </label>
              <NumberField label="Measurement seed" value={form.quantumSeed} min={0} error={errors.quantumSeed} className="max-w-48"
                onChange={(v) => onChange({ ...form, quantumSeed: v })} />
            </div>
            <FieldError id="qpca-components-error" message={errors.pcaComponents} />
            <FieldError id="qpca-error" message={errors.reduction} />
            <ul className="space-y-1 text-muted-foreground">
              <li><strong className="text-foreground">Fitted on the full dataset:</strong> {validation.n_rows ?? "all"} rows × {named ? effective : totalFeatures} features, z-score.</li>
              <li><strong className="text-foreground">Clustered on your subset:</strong> {form.nSamples} rows.</li>
              {named && <li>Silhouette uses all {totalFeatures} scaled original features.</li>}
              {form.reduction === "compare_pca" && <li><strong className="text-foreground">Paired:</strong> {runCount(form)} runs (at most {MAX_COMPARE_RUNS}).</li>}
              <li>A failed measured fit never falls back to classical PCA.</li>
            </ul>
            {preset && tomography != null && (
              <details className="text-xs text-muted-foreground">
                <summary className="cursor-pointer hover:text-foreground">Planned measurement budget</summary>
                <p className="mt-1">{featureQubits} PCA feature qubits · {preset.phase_bits} phase qubits ·{" "}
                  {preset.discovery_shots.toLocaleString("en-US")} discovery shots ·{" "}
                  {preset.tomography_shots_per_basis.toLocaleString("en-US")} shots × {tomography} tomography settings.</p>
              </details>
            )}
          </div>
        )}
      </fieldset>
    </Section>
  );
}
