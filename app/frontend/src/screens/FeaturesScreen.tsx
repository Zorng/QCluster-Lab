import type { Capabilities, DatasetValidation } from "../api/types";
import { FieldError, NumberField, Section } from "../components/common";
import { humanReason } from "../state/format";
import { featuresStepValid, type FieldErrors, type FormState } from "../state/form";

interface Props {
  validation: DatasetValidation;
  capabilities: Capabilities | null;
  form: FormState;
  errors: FieldErrors;
  onChange: (next: FormState) => void;
  onContinue: () => void;
}

const GROUP_NAMES: Record<string, string> = { mean: "Mean", se: "Standard error", worst: "Worst" };

export function FeaturesScreen({ validation, capabilities, form, errors, onChange, onContinue }: Props) {
  const all = validation.features.map((f) => f.name);
  const groups = [...new Set(validation.features.map((f) => f.group))];
  const qpca = capabilities?.options.find((o) => o.id === "quantum_pca");
  const toggle = (name: string, on: boolean) =>
    onChange({ ...form, features: on ? all.filter((f) => f === name || form.features.includes(f)) : form.features.filter((f) => f !== name) });

  return (
    <>
      <Section title={`Features (${form.features.length} of ${all.length} selected)`} id="features-title">
        <div className="actions">
          <button type="button" onClick={() => onChange({ ...form, features: [...all] })}>Select all</button>
          <button type="button" onClick={() => onChange({ ...form, features: [] })}>Clear</button>
        </div>
        {groups.map((group) => (
          <fieldset key={group} className="feature-group">
            <legend>{GROUP_NAMES[group] ?? group}</legend>
            {validation.features.filter((f) => f.group === group).map((f) => (
              <label key={f.name} className="check">
                <input type="checkbox" checked={form.features.includes(f.name)} onChange={(e) => toggle(f.name, e.target.checked)} />
                {humanReason(f.name.replace(`${group}_`, ""))}
              </label>
            ))}
          </fieldset>
        ))}
        <p className="muted">“{validation.reference?.name}” is not listed: it is reference data for evaluation only.</p>
        <FieldError id="features-error" message={errors.features} />
      </Section>

      <Section title="Preprocessing" id="prep-title">
        <fieldset>
          <legend>Scaling</legend>
          {(["zscore", "range"] as const).map((s) => (
            <label key={s} className="option">
              <input type="radio" name="scaling" checked={form.scaling === s} onChange={() => onChange({ ...form, scaling: s })} />
              {s === "zscore" ? "z-score (mean 0, standard deviation 1)" : "range (centered, divided by max − min)"}
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend>Reduction</legend>
          <label className="option">
            <input type="radio" name="reduction" checked={form.reduction === "none"} onChange={() => onChange({ ...form, reduction: "none" })} />
            None
          </label>
          <label className="option">
            <input type="radio" name="reduction" checked={form.reduction === "pca"} onChange={() => onChange({ ...form, reduction: "pca" })} />
            Classical PCA
          </label>
          {form.reduction === "pca" && (
            <NumberField label="Components" value={form.pcaComponents} min={1} error={errors.pcaComponents}
              onChange={(v) => onChange({ ...form, pcaComponents: v })} />
          )}
          <label className="option disabled">
            <input type="radio" name="reduction" disabled aria-describedby="qpca-reason" />
            Quantum PCA <span className="pill">demonstration only</span>{" "}
            <span className="muted" id="qpca-reason">{qpca?.reason}. See notebook 04 and 05.</span>
          </label>
        </fieldset>
        <div className="actions">
          <button type="button" className="primary" onClick={onContinue} disabled={!featuresStepValid(errors)}>
            Continue to experiment
          </button>
        </div>
      </Section>
    </>
  );
}
