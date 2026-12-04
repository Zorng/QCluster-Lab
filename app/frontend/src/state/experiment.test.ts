import { defaultForm } from "./form";
import { canOpen, configFingerprint, errorsFor, expectedOutput, freshWizard, needsReview, stageStatus, upstreamFingerprint, type WizardState } from "./experiment";
import { loadExperiments, rememberExperiment, type ExperimentEntry } from "./history";

const features = Array.from({ length: 30 }, (_, i) => `f${i}`);
const form = defaultForm(features);
const validation = { n_rows: 569 } as Parameters<typeof expectedOutput>[2];

function confirmedThrough(stages: ("data" | "preprocessing" | "representation" | "clustering")[]): WizardState {
  const wizard = freshWizard();
  for (const s of stages) wizard.confirmed[s] = upstreamFingerprint(s, form);
  return { ...wizard, current: "review" };
}

describe("experiment pipeline state", () => {
  it("flags only stages downstream of a change, never the changed stage itself", () => {
    const wizard = confirmedThrough(["data", "preprocessing", "representation", "clustering"]);
    const changed = { ...form, scaling: "range" as const };                       // Preprocessing
    expect(needsReview("data", changed, wizard)).toBe(false);
    expect(needsReview("preprocessing", changed, wizard)).toBe(false);
    expect(needsReview("representation", changed, wizard)).toBe(true);
    expect(needsReview("clustering", changed, wizard)).toBe(true);
    expect(stageStatus("clustering", changed, {}, wizard, false)).toBe("needs_review");
    expect(stageStatus("clustering", form, {}, wizard, false)).toBe("complete");   // changed back: nothing to review
  });

  it("opens stages only once everything before them was confirmed, and results only after a submission", () => {
    const wizard = confirmedThrough(["data", "preprocessing"]);
    expect(canOpen("representation", form, wizard)).toBe(true);
    expect(canOpen("clustering", form, wizard)).toBe(false);
    expect(canOpen("results", form, wizard)).toBe(false);
    expect(canOpen("results", form, { ...wizard, submitted: configFingerprint(form) })).toBe(true);
  });

  it("assigns each validation message to the stage where it can be fixed", () => {
    const errors = { features: "Select at least one feature.", pcaComponents: "Too many.", nSamples: "Too few." };
    expect(errorsFor("data", errors)).toEqual(["Select at least one feature."]);
    expect(errorsFor("representation", errors)).toEqual(["Too many."]);
    expect(errorsFor("clustering", errors)).toEqual(["Too few."]);
  });

  it("describes expected outputs from the settings alone", () => {
    expect(expectedOutput("data", form, validation)).toBe("569 samples × 30 features (the diagnosis is kept for evaluation only)");
    expect(expectedOutput("representation", { ...form, reduction: "pca", pcaComponents: 4 }, validation))
      .toBe("40 samples × 30 features → 4 retained components, fitted on the clustered subset");
    expect(expectedOutput("representation", { ...form, reduction: "quantum_pca", pcaComponents: 2 }, validation))
      .toMatch(/^569 samples × 30 features → 2 measured components \(simulated\)/);
    expect(expectedOutput("data", form, null)).toMatch(/^\? samples/);              // unknown, never invented
  });
});

describe("experiment history storage", () => {
  const entry = (id: string): ExperimentEntry => ({ comparison_id: id, submitted_at: "2026-12-04T10:00:00Z", mode: "live", summary: [["Runs", "3"]], run_count: 3 });
  const memory = () => { const data = new Map<string, string>(); return { getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => void data.set(k, v) }; };

  it("keeps the newest first without duplicates", () => {
    const store = memory();
    rememberExperiment(entry("a"), store);
    rememberExperiment(entry("b"), store);
    expect(rememberExperiment(entry("a"), store).map((e) => e.comparison_id)).toEqual(["a", "b"]);
  });

  it("survives corrupted or foreign storage", () => {
    expect(loadExperiments({ getItem: () => "{not json" })).toEqual([]);
    expect(loadExperiments({ getItem: () => JSON.stringify([{ nope: 1 }, entry("ok")]) }).map((e) => e.comparison_id)).toEqual(["ok"]);
    expect(rememberExperiment(entry("x"), { getItem: () => null, setItem: () => { throw new Error("quota"); } })).toHaveLength(1);
  });
});
