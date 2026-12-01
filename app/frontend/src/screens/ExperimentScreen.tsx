import type { Capabilities, MethodId } from "../api/types";
import { FieldError, NumberField, Section } from "../components/common";
import { METHOD_LABELS } from "../state/format";
import { PRESETS, applyPreset, selectedMethods, type FieldErrors, type FormState, type PresetId } from "../state/form";

interface Props {
  capabilities: Capabilities | null;
  form: FormState;
  errors: FieldErrors;
  submitting: boolean;
  submitError: string | null;
  onChange: (next: FormState) => void;
  onSubmit: () => void;
}

type Group = "graph" | "kmeans" | "qaoa";

export function ExperimentScreen({ capabilities, form, errors, submitting, submitError, onChange, onSubmit }: Props) {
  const methods = selectedMethods(form);
  const valid = Object.keys(errors).length === 0;
  const methodOption = (id: MethodId) => capabilities?.options.find((o) => o.area === "method" && o.id === id);
  const set = <K extends keyof FormState>(key: K, value: FormState[K]) => onChange({ ...form, [key]: value });
  /** Setter for one field inside a settings group, e.g. setIn("qaoa", "p"). */
  const setIn = <G extends Group, K extends keyof FormState[G]>(group: G, key: K) =>
    (value: FormState[G][K]) => onChange({ ...form, [group]: { ...form[group], [key]: value } });
  const usesGraph = form.methods.spectral || form.methods.qaoa;

  return (
    <form onSubmit={(e) => { e.preventDefault(); if (valid && !submitting) onSubmit(); }}>
      <Section title="Preset" id="preset-title">
        <fieldset className="presets">
          <legend>Start from a prepared setup</legend>
          {(Object.keys(PRESETS) as PresetId[]).map((id) => (
            <button key={id} type="button" className="preset" onClick={() => onChange(applyPreset(form, id, capabilities))}>
              <strong>{PRESETS[id].label}</strong>
              <span>{PRESETS[id].description}</span>
            </button>
          ))}
        </fieldset>
      </Section>

      <Section title="Experiment" id="experiment-title">
        <fieldset>
          <legend>Subset (random rows, chosen without labels)</legend>
          <div className="row">
            <NumberField label="Samples" value={form.nSamples} onChange={(v) => set("nSamples", v)} error={errors.nSamples} min={2} />
            <NumberField label="Seed" value={form.subsetSeed} onChange={(v) => set("subsetSeed", v)} error={errors.subsetSeed} min={0} />
          </div>
        </fieldset>
        <fieldset>
          <legend>Methods</legend>
          {(["kmeans", "spectral", "qaoa"] as MethodId[]).map((id) => {
            const option = methodOption(id);
            const supported = option?.status === "supported";
            const checked = form.methods[id];
            return (
              <label key={id} className={`check ${supported ? "" : "disabled"}`}>
                {/* An unsupported method can always be unticked, never ticked. */}
                <input type="checkbox" checked={checked} disabled={!supported && !checked}
                  onChange={(e) => set("methods", { ...form.methods, [id]: e.target.checked })} />
                {METHOD_LABELS[id]}
                {id === "qaoa" && <span className="muted"> (ideal simulation, one qubit per sample)</span>}
                {!supported && <span className="muted"> — {option?.reason ?? "not available"}</span>}
              </label>
            );
          })}
          <FieldError id="methods-error" message={errors.methods} />
        </fieldset>
        <fieldset>
          <legend>Evaluation (diagnoses are used only after clustering)</legend>
          {(["silhouette", "ari"] as const).map((m) => (
            <label key={m} className="check">
              <input type="checkbox" checked={form.metrics[m]} onChange={(e) => set("metrics", { ...form.metrics, [m]: e.target.checked })} />
              {m === "ari" ? "ARI against reference diagnoses" : "Silhouette (shared scaled original space)"}
            </label>
          ))}
          <FieldError id="metrics-error" message={errors.metrics} />
        </fieldset>

        <details className="advanced">
          <summary>Advanced settings</summary>
          {usesGraph && (
            <fieldset>
              <legend>Similarity graph (spectral and QAOA)</legend>
              <label className="field">
                Kind
                <select value={form.graph.kind} onChange={(e) => setIn("graph", "kind")(e.target.value as FormState["graph"]["kind"])}>
                  <option value="full_rbf">Full RBF</option>
                  <option value="knn_rbf">k-NN RBF</option>
                </select>
              </label>
              <label className="field">
                σ
                <select value={form.graph.sigmaMode} onChange={(e) => setIn("graph", "sigmaMode")(e.target.value as "median" | "fixed")}>
                  <option value="median">Median pairwise distance</option>
                  <option value="fixed">Fixed value</option>
                </select>
              </label>
              {form.graph.sigmaMode === "fixed" && (
                <NumberField label="σ value" step={0.1} value={form.graph.sigma} error={errors.sigma} onChange={setIn("graph", "sigma")} />
              )}
              {form.graph.kind === "knn_rbf" && (
                <>
                  <NumberField label="Neighbours" value={form.graph.nNeighbors} error={errors.nNeighbors} min={1}
                    onChange={setIn("graph", "nNeighbors")} />
                  <label className="field">
                    Symmetrize
                    <select value={form.graph.symmetrization}
                      onChange={(e) => setIn("graph", "symmetrization")(e.target.value as "union" | "mutual")}>
                      <option value="union">union (either chose the other)</option>
                      <option value="mutual">mutual (both chose each other)</option>
                    </select>
                  </label>
                </>
              )}
            </fieldset>
          )}
          {form.methods.kmeans && (
            <fieldset>
              <legend>K-Means</legend>
              <div className="row">
                <NumberField label="Starts" value={form.kmeans.nInit} error={errors.kmeansNInit} min={1} onChange={setIn("kmeans", "nInit")} />
                <NumberField label="K-Means seed" value={form.kmeans.randomState} error={errors.kmeansRandomState} min={0}
                  onChange={setIn("kmeans", "randomState")} />
              </div>
            </fieldset>
          )}
          {form.methods.qaoa && (
            <fieldset>
              <legend>QAOA</legend>
              <div className="row">
                <NumberField label="Depth p" value={form.qaoa.p} error={errors.qaoaP} min={1} onChange={setIn("qaoa", "p")} />
                <NumberField label="Penalty λ" step={0.1} value={form.qaoa.penalty} error={errors.qaoaPenalty} min={0}
                  onChange={setIn("qaoa", "penalty")} />
                <NumberField label="Training shots (0 = exact)" value={form.qaoa.optimizationShots} error={errors.qaoaOptimizationShots}
                  min={0} onChange={setIn("qaoa", "optimizationShots")} />
                <NumberField label="Final shots" value={form.qaoa.finalShots} error={errors.qaoaFinalShots} min={1}
                  onChange={setIn("qaoa", "finalShots")} />
              </div>
              <div className="row">
                <label className="field">
                  Optimizer
                  <select value={form.qaoa.optimizer} onChange={(e) => setIn("qaoa", "optimizer")(e.target.value as FormState["qaoa"]["optimizer"])}>
                    {(methodOption("qaoa")?.optimizers ?? ["cobyla"]).map((o) => <option key={o} value={o}>{o.toUpperCase()}</option>)}
                  </select>
                </label>
                <NumberField label="Budget (evaluations)" value={form.qaoa.maxEvaluations} error={errors.qaoaBudget} min={1}
                  onChange={setIn("qaoa", "maxEvaluations")} />
                <NumberField label="Starting angle" step={0.1} value={form.qaoa.initialAngle} error={errors.qaoaInitial}
                  onChange={setIn("qaoa", "initialAngle")} />
              </div>
            </fieldset>
          )}
        </details>

        {submitError && <p className="field-error" role="alert">Submission failed: {submitError}</p>}
        <div className="actions">
          <button type="submit" className="primary" disabled={!valid || submitting} aria-describedby={!valid ? "run-blocked" : undefined}>
            {submitting ? "Submitting…" : `Run ${methods.length} experiment${methods.length === 1 ? "" : "s"}`}
          </button>
          {!valid && <span id="run-blocked" className="muted">Fix the highlighted settings to run.</span>}
        </div>
      </Section>
    </form>
  );
}
