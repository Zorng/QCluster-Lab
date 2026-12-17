// Experiment form: defaults, presets, validation and serialization to the contract's
// POST /runs body. Pure functions, so the rules are tested without rendering anything.

import { DEFAULT_SETTINGS, type RunDefaults } from "./settings";
import { NOISE_CONDITIONS, type Capabilities, type MethodId, type MethodRequest, type NoiseCondition, type SubmitRequest } from "../api/types";

/** Used only before capabilities/validation have loaded; afterwards the server's values apply. */
export const REFERENCE_COLUMN = "diagnosis";
export const QAOA_MAX_SAMPLES_FALLBACK = 20;

export interface FormState {
  datasetId: string;
  features: string[];
  scaling: "zscore" | "range";
  /** quantum_pca (#71): measured PCA fitted by the server on every row and feature (bounded preset). */
  /** compare_pca (#78): classical AND quantum-assisted PCA fitted on the same full population; every method runs on both. */
  reduction: "none" | "pca" | "quantum_pca" | "compare_pca";
  /** Measurement seed for quantum-assisted PCA. */
  quantumSeed: number;
  pcaComponents: number;
  nSamples: number;
  subsetSeed: number;
  methods: Record<MethodId, boolean>;
  metrics: { silhouette: boolean; ari: boolean };
  graph: {
    kind: "full_rbf" | "knn_rbf";
    sigmaMode: "median" | "fixed";
    sigma: number;
    nNeighbors: number;
    symmetrization: "union" | "mutual";
  };
  kmeans: { nInit: number; randomState: number };
  qaoa: {
    p: number;
    penalty: number;
    optimizationShots: number;
    finalShots: number;
    seed: number;
    /** One optimized QAOA run per selected optimizer (and condition), compared side by side. */
    optimizers: Optimizer[];
    maxEvaluations: number;
    initialAngle: number;
    /** Paired conditions to run at the same angles and seed (one QAOA entry each). */
    conditions: Record<NoiseCondition, boolean>;
    angles: "optimize" | "frozen";
    frozenAngles: number[];
    sourceRunId: string;
  };
}

export const NOISE_LABELS: Record<NoiseCondition, string> = {
  ideal: "Ideal", gate: "Gate noise", readout: "Readout noise", gate_and_readout: "Gate + readout",
};
const usesGate = (c: NoiseCondition) => c === "gate" || c === "gate_and_readout";
const usesReadout = (c: NoiseCondition) => c === "readout" || c === "gate_and_readout";

export function selectedConditions(form: FormState): NoiseCondition[] {
  return form.methods.qaoa ? NOISE_CONDITIONS.filter((c) => form.qaoa.conditions[c]) : [];
}

/** The live quantum-assisted PCA preset (#71); its budget is the server's, never the client's. */
export const QUANTUM_PCA_PRESET = "wdbc_full_feature_v1";

export function pcaCapability(form: FormState, allFeatureCount: number, capabilities: Capabilities | null) {
  const options = capabilities?.options ?? [];
  const selected = options.find((option) => option.id === "quantum_pca_selected" && option.status === "supported");
  return form.features.length < allFeatureCount && selected
    ? selected : options.find((option) => option.id === "quantum_pca");
}

export function effectiveFeatureCount(form: FormState, constantFeatures: string[]): number {
  return form.features.filter((name) => !constantFeatures.includes(name)).length;
}

export const OPTIMIZERS = ["cobyla", "spsa", "adam"] as const;
export type Optimizer = (typeof OPTIMIZERS)[number];
export const OPTIMIZER_LABELS: Record<string, string> = { cobyla: "COBYLA", spsa: "SPSA", adam: "Adam" };

/** Optimizers that apply: all selected ones when angles are optimized; none (fixed angles) otherwise. */
export function selectedOptimizers(form: FormState): (Optimizer | null)[] {
  return form.qaoa.angles === "frozen" ? [null] : OPTIMIZERS.filter((o) => form.qaoa.optimizers.includes(o));
}

/** One run per K-Means/spectral selection, plus one per QAOA condition × optimizer. */
export function runCount(form: FormState): number {
  const perRepresentation = Number(form.methods.kmeans) + Number(form.methods.spectral) + selectedConditions(form).length * selectedOptimizers(form).length;
  return form.reduction === "compare_pca" ? 2 * perRepresentation : perRepresentation;
}

/** #78: the server runs every method on both representations, at most this many runs in one submission. */
export const MAX_COMPARE_RUNS = 12;

/** Quantum-assisted PCA alone, or as one branch of the comparison: both use the server's preset. */
export const usesQuantumPreset = (form: FormState) => form.reduction === "quantum_pca" || form.reduction === "compare_pca";

function executionLimit(capabilities: Capabilities | null, id: "gate_noise" | "readout_noise"): number {
  return capabilities?.options.find((o) => o.area === "execution" && o.id === id)?.limits?.n_samples?.max ?? 8;
}

export function noiseSupported(capabilities: Capabilities | null, condition: NoiseCondition): boolean {
  if (condition === "ideal" || !capabilities) return true;
  const supported = (id: string) => capabilities.options.some((o) => o.area === "execution" && o.id === id && o.status === "supported");
  return (!usesGate(condition) || supported("gate_noise")) && (!usesReadout(condition) || supported("readout_noise"));
}

export type PresetId = "classical" | "small_qaoa" | "noise_study";

export const PRESETS: Record<PresetId, { label: string; description: string }> = {
  classical: { label: "Classical baselines", description: "K-Means + spectral · 40 samples · seed 42" },
  small_qaoa: { label: "Small QAOA", description: "QAOA p = 1 + K-Means + spectral · 12 samples" },
  noise_study: { label: "Noise study", description: "QAOA at frozen angles under gate noise · 8 samples" },
};

/** A new form: the "classical" preset on top of the user's run defaults (Settings page). */
export function defaultForm(features: string[], datasetId = "wdbc", defaults: RunDefaults = DEFAULT_SETTINGS.runDefaults): FormState {
  const d = defaults;
  return applyPreset(
    {
      datasetId,
      features: [...features],
      scaling: d.scaling,
      reduction: "pca",
      pcaComponents: d.pcaComponents,
      quantumSeed: 7,
      nSamples: 40,
      subsetSeed: 42,
      methods: { kmeans: true, spectral: true, qaoa: false },
      metrics: { silhouette: true, ari: true },
      graph: { kind: "knn_rbf", sigmaMode: "median", sigma: 1, nNeighbors: 10, symmetrization: "union" },
      kmeans: { nInit: d.kmeansNInit, randomState: d.kmeansSeed },
      qaoa: {
        p: d.qaoaP, penalty: d.penalty, optimizationShots: d.optimizationShots, finalShots: d.finalShots, seed: d.qaoaSeed,
        optimizers: [d.optimizer], maxEvaluations: d.maxEvaluations, initialAngle: d.initialAngle,
        conditions: { ideal: true, gate: false, readout: false, gate_and_readout: false },
        angles: "optimize", frozenAngles: Array.from({ length: 2 * d.qaoaP }, () => d.initialAngle), sourceRunId: "",
      },
    },
    "classical",
  );
}

/** True unless capabilities have loaded and say the method is not supported. */
export function methodSupported(capabilities: Capabilities | null, method: MethodId): boolean {
  if (!capabilities) return true;
  return capabilities.options.some((o) => o.area === "method" && o.id === method && o.status === "supported");
}

/** A preset never selects a method the server says is unavailable. */
export function applyPreset(form: FormState, preset: PresetId, capabilities: Capabilities | null = null): FormState {
  const next = presetForm(form, preset);
  const methods = { ...next.methods };
  (Object.keys(methods) as MethodId[]).forEach((m) => { methods[m] = methods[m] && methodSupported(capabilities, m); });
  const conditions = { ...next.qaoa.conditions };
  NOISE_CONDITIONS.forEach((c) => { conditions[c] = conditions[c] && noiseSupported(capabilities, c); });
  return { ...next, methods, qaoa: { ...next.qaoa, conditions } };
}

function presetForm(form: FormState, preset: PresetId): FormState {
  if (preset === "classical") {
    return {
      ...form, nSamples: 40, subsetSeed: 42,
      methods: { kmeans: true, spectral: true, qaoa: false },
      graph: { ...form.graph, kind: "knn_rbf", sigmaMode: "median", nNeighbors: 10, symmetrization: "union" },
    };
  }
  if (preset === "noise_study") {
    return {
      ...form, nSamples: 8, subsetSeed: 4801,
      methods: { kmeans: false, spectral: false, qaoa: true },
      graph: { ...form.graph, kind: "full_rbf", sigmaMode: "median" },
      qaoa: { ...form.qaoa, p: 1, angles: "frozen", frozenAngles: form.qaoa.frozenAngles.slice(0, 2),
        conditions: { ideal: false, gate: true, readout: false, gate_and_readout: false } },
    };
  }
  return {
    ...form, nSamples: 12, subsetSeed: 42,
    methods: { kmeans: true, spectral: true, qaoa: true },
    graph: { ...form.graph, kind: "full_rbf", sigmaMode: "median" },
    qaoa: { ...form.qaoa, p: 1, angles: "optimize", conditions: { ideal: true, gate: false, readout: false, gate_and_readout: false } },
  };
}

export function selectedMethods(form: FormState): MethodId[] {
  return (Object.keys(form.methods) as MethodId[]).filter((m) => form.methods[m]);
}

export function qaoaMaxSamples(capabilities: Capabilities | null): number {
  const option = capabilities?.options.find((o) => o.area === "method" && o.id === "qaoa");
  return option?.limits?.n_samples?.max ?? QAOA_MAX_SAMPLES_FALLBACK;
}

export type FieldErrors = Partial<Record<string, string>>;

const isInt = (v: number) => Number.isInteger(v);

/**
 * Client-side checks mirroring the contract's limits, read from /capabilities and the dataset
 * validation where they exist. The API checks again and must not trust these.
 */
export function validateForm(
  form: FormState, allFeatures: string[], capabilities: Capabilities | null, referenceColumn = REFERENCE_COLUMN,
  constantFeatures: string[] = [], fitRows?: number | null,
): FieldErrors {
  const errors: FieldErrors = {};
  const minRows = capabilities?.limits.n_samples.min ?? 2;
  const maxRows = capabilities?.limits.n_samples.max ?? 569;
  const methods = selectedMethods(form);

  if (form.features.length === 0) errors.features = "Select at least one feature.";
  if (form.features.includes(referenceColumn)) {
    errors.features = "The diagnosis is reference data for evaluation only; it cannot be a feature.";
  }
  const unknown = form.features.filter((f) => f !== referenceColumn && !allFeatures.includes(f));
  if (unknown.length) errors.features = `Unknown feature: ${unknown.join(", ")}.`;

  if (!isInt(form.nSamples) || form.nSamples < minRows || form.nSamples > maxRows) {
    errors.nSamples = `Subset size must be a whole number from ${minRows} to ${maxRows}.`;
  } else if (form.methods.qaoa && form.nSamples > qaoaMaxSamples(capabilities)) {
    errors.nSamples =
      `QAOA supports up to ${qaoaMaxSamples(capabilities)} samples (one qubit per sample). You selected ${form.nSamples}.`;
  }
  if (!isInt(form.subsetSeed) || form.subsetSeed < 0) errors.subsetSeed = "Seed must be a whole number ≥ 0.";

  if (form.reduction === "compare_pca" && runCount(form) > MAX_COMPARE_RUNS) {
    errors.compareRuns = `A PCA comparison runs every method on both representations: at most ${MAX_COMPARE_RUNS} runs. You selected ${runCount(form)}.`;
  }
  if (usesQuantumPreset(form)) {
    const option = pcaCapability(form, allFeatures.length, capabilities);
    const preset = option?.preset;
    if (capabilities && option?.status !== "supported") {
      errors.reduction = `Quantum-assisted PCA is not available on this server${option?.reason ? `: ${option.reason}` : "."}`;
    } else if (preset) {
      if (option?.id === "quantum_pca_selected") {
        const effective = effectiveFeatureCount(form, constantFeatures);
        const allowed = preset.components.filter((k) => k < effective && k < (fitRows ?? maxRows));
        if (effective < 2) errors.reduction = "Select at least 2 nonconstant features for measured PCA.";
        else if (!allowed.includes(form.pcaComponents)) {
          errors.pcaComponents = `Choose ${allowed.join(" or ")} retained components for ${effective} nonconstant features.`;
        }
      } else if (!preset.components.includes(form.pcaComponents)) {
        errors.pcaComponents = `Quantum-assisted PCA keeps ${preset.components.join(" or ")} components. You selected ${form.pcaComponents}.`;
      }
      if (option?.id !== "quantum_pca_selected" && form.features.length !== allFeatures.length) {
        errors.reduction = `Quantum-assisted PCA is fitted on all ${allFeatures.length} features. You selected ${form.features.length}.`;
      } else if (!errors.reduction && form.scaling !== preset.scaling) {
        errors.reduction = `Quantum-assisted PCA uses ${preset.scaling === "zscore" ? "z-score" : preset.scaling} scaling. You selected ${form.scaling === "zscore" ? "z-score" : form.scaling}.`;
      }
    }
    if (!isInt(form.quantumSeed) || form.quantumSeed < 0) errors.quantumSeed = "Measurement seed must be a whole number ≥ 0.";
  }
  if (form.reduction === "pca") {
    const maxK = Math.min(form.nSamples - 1, form.features.length);
    if (!isInt(form.pcaComponents) || form.pcaComponents < 1 || form.pcaComponents > maxK) {
      errors.pcaComponents = `PCA components must be from 1 to ${Math.max(maxK, 1)} for ${form.nSamples} samples and ${form.features.length} features.`;
    }
  }
  if (methods.length === 0) errors.methods = "Select at least one method.";
  if (!form.metrics.silhouette && !form.metrics.ari) errors.metrics = "Select at least one metric.";
  // The package scores ARI in the shared evaluation space and always reports Silhouette there too.
  else if (form.metrics.ari && !form.metrics.silhouette) {
    errors.metrics = "ARI is scored in the shared evaluation space, where Silhouette is always reported too: keep Silhouette selected.";
  }

  if (form.methods.spectral || form.methods.qaoa) {
    if (form.graph.sigmaMode === "fixed" && !(form.graph.sigma > 0)) errors.sigma = "σ must be greater than 0.";
    if (form.graph.kind === "knn_rbf") {
      if (!isInt(form.graph.nNeighbors) || form.graph.nNeighbors < 1 || form.graph.nNeighbors >= form.nSamples) {
        errors.nNeighbors = `Neighbours must be a whole number from 1 to ${form.nSamples - 1} (fewer than the samples).`;
      }
    }
  }
  if (form.methods.qaoa) {
    const q = form.qaoa;
    if (!isInt(q.p) || q.p < 1) errors.qaoaP = "Depth p must be a whole number ≥ 1.";
    if (!(q.penalty >= 0)) errors.qaoaPenalty = "λ must be ≥ 0.";
    if (!isInt(q.optimizationShots) || q.optimizationShots < 0) {
      errors.qaoaOptimizationShots = "Training shots must be a whole number ≥ 0 (0 = exact expectation).";
    }
    if (!isInt(q.finalShots) || q.finalShots < 1) errors.qaoaFinalShots = "Final shots must be a whole number ≥ 1.";
    if (!isInt(q.maxEvaluations) || q.maxEvaluations < 1) errors.qaoaBudget = "Budget must be a whole number ≥ 1.";
    if (!Number.isFinite(q.initialAngle)) errors.qaoaInitial = "Starting angle must be a number.";
    const conditions = selectedConditions(form);
    const noisy = conditions.filter((c) => c !== "ideal");
    if (conditions.length !== 1) errors.qaoaConditions = "Choose one QAOA condition.";
    if (q.angles === "optimize" && q.optimizers.length === 0) errors.qaoaOptimizers = "Select at least one optimizer.";
    // Gate noise can only run at frozen angles; readout noise is also applied during training (#55).
    if (noisy.some(usesGate) && q.angles !== "frozen") {
      errors.qaoaAngles = "Gate noise runs at frozen angles: choose “Frozen angles”, or untick the gate-noise conditions to optimize under readout noise.";
    }
    if (q.angles === "frozen" && (q.frozenAngles.length !== 2 * q.p || !q.frozenAngles.every(Number.isFinite))) {
      errors.qaoaFrozen = `Enter ${2 * q.p} frozen angles (γ and β for each of the ${q.p} layer${q.p === 1 ? "" : "s"}).`;
    }
    // The exact limit that blocks the run, named by noise model, with the user's value.
    const gateLimit = executionLimit(capabilities, "gate_noise");
    const readoutLimit = executionLimit(capabilities, "readout_noise");
    if (!errors.nSamples && noisy.some(usesGate) && form.nSamples > gateLimit) {
      errors.nSamples = `Gate noise supports up to ${gateLimit} samples (density-matrix simulation). You selected ${form.nSamples}.`;
    } else if (!errors.nSamples && noisy.some(usesReadout) && form.nSamples > readoutLimit) {
      errors.nSamples = `Readout noise supports up to ${readoutLimit} samples (one calibration row per qubit). You selected ${form.nSamples}.`;
    }
  }
  if (form.methods.kmeans && (!isInt(form.kmeans.nInit) || form.kmeans.nInit < 1)) {
    errors.kmeansNInit = "Starts must be a whole number ≥ 1.";
  }
  if (form.methods.kmeans && (!isInt(form.kmeans.randomState) || form.kmeans.randomState < 0)) {
    errors.kmeansRandomState = "Seed must be a whole number ≥ 0, so the run can be reproduced.";
  }
  return errors;
}

function graphPayload(form: FormState): Record<string, unknown> {
  const g = form.graph;
  return {
    kind: g.kind,
    sigma: g.sigmaMode === "median" ? "median_pairwise_distance" : g.sigma,
    ...(g.kind === "knn_rbf" ? { n_neighbors: g.nNeighbors, symmetrization: g.symmetrization } : {}),
  };
}

/** The contract's POST /runs body. All 30 features selected -> `features` omitted. */
export function serializeForm(form: FormState, allFeatures: string[], capabilities: Capabilities | null = null): SubmitRequest {
  const methods: MethodRequest[] = [];
  if (form.methods.kmeans) {
    methods.push({ method: "kmeans", config: { n_init: form.kmeans.nInit, random_state: form.kmeans.randomState } });
  }
  if (form.methods.spectral) methods.push({ method: "spectral", graph: graphPayload(form) });
  const q = form.qaoa;
  for (const condition of selectedConditions(form)) for (const optimizer of selectedOptimizers(form)) {
    const base: MethodRequest = {
      method: "qaoa", graph: graphPayload(form),
      config: { p: q.p, penalty: q.penalty, optimization_shots: q.optimizationShots, final_shots: q.finalShots, seed: q.seed },
      noise: condition === "ideal" ? null : { gate: usesGate(condition), readout: usesReadout(condition) },
    };
    methods.push(q.angles === "frozen"
      ? { ...base, parameters: [...q.frozenAngles], parameter_source_run_id: q.sourceRunId.trim() || null }
      : { ...base, optimizer: { method: optimizer! },
          budget: { max_objective_evaluations: q.maxEvaluations, max_shots: q.optimizationShots > 0 ? q.maxEvaluations * q.optimizationShots : 0 },
          initial_parameters: Array.from({ length: 2 * q.p }, () => q.initialAngle) });
  }
  const allSelected = form.features.length === allFeatures.length && allFeatures.every((f) => form.features.includes(f));
  return {
    dataset_id: form.datasetId,
    subset: { n_samples: form.nSamples, seed: form.subsetSeed },
    ...(allSelected ? {} : { features: allFeatures.filter((f) => form.features.includes(f)) }),
    preprocessing: usesQuantumPreset(form)
      ? { scaling: form.scaling, pca_components: form.pcaComponents, pca_method: form.reduction === "compare_pca" ? "compare" : "quantum",
          quantum_pca: { preset: pcaCapability(form, allFeatures.length, capabilities)?.preset?.preset ?? QUANTUM_PCA_PRESET,
            seed: form.quantumSeed } }
      : { scaling: form.scaling, pca_components: form.reduction === "pca" ? form.pcaComponents : null },
    methods,
    evaluation: {
      metrics: (["silhouette", "ari"] as const).filter((m) => form.metrics[m]),
      space: "zscore_original_features",
    },
  };
}
