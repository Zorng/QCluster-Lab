// Experiment form: defaults, presets, validation and serialization to the contract's
// POST /runs body. Pure functions, so the rules are tested without rendering anything.

import type { Capabilities, MethodId, MethodRequest, SubmitRequest } from "../api/types";

/** Used only before capabilities/validation have loaded; afterwards the server's values apply. */
export const REFERENCE_COLUMN = "diagnosis";
export const QAOA_MAX_SAMPLES_FALLBACK = 20;

export interface FormState {
  datasetId: string;
  features: string[];
  scaling: "zscore" | "range";
  reduction: "none" | "pca";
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
    optimizer: "cobyla" | "spsa" | "adam";
    maxEvaluations: number;
    initialAngle: number;
  };
}

export type PresetId = "classical" | "small_qaoa";

export const PRESETS: Record<PresetId, { label: string; description: string }> = {
  classical: { label: "Classical baselines", description: "K-Means + spectral · 40 samples · seed 42" },
  small_qaoa: { label: "Small QAOA", description: "QAOA p = 1 + K-Means + spectral · 12 samples" },
};

export function defaultForm(features: string[], datasetId = "wdbc"): FormState {
  return applyPreset(
    {
      datasetId,
      features: [...features],
      scaling: "zscore",
      reduction: "pca",
      pcaComponents: 2,
      nSamples: 40,
      subsetSeed: 42,
      methods: { kmeans: true, spectral: true, qaoa: false },
      metrics: { silhouette: true, ari: true },
      graph: { kind: "knn_rbf", sigmaMode: "median", sigma: 1, nNeighbors: 10, symmetrization: "union" },
      kmeans: { nInit: 10, randomState: 42 },
      qaoa: {
        p: 1, penalty: 1, optimizationShots: 0, finalShots: 1024, seed: 1234,
        optimizer: "cobyla", maxEvaluations: 80, initialAngle: 0.2,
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
  return { ...next, methods };
}

function presetForm(form: FormState, preset: PresetId): FormState {
  if (preset === "classical") {
    return {
      ...form, nSamples: 40, subsetSeed: 42,
      methods: { kmeans: true, spectral: true, qaoa: false },
      graph: { ...form.graph, kind: "knn_rbf", sigmaMode: "median", nNeighbors: 10, symmetrization: "union" },
    };
  }
  return {
    ...form, nSamples: 12, subsetSeed: 42,
    methods: { kmeans: true, spectral: true, qaoa: true },
    graph: { ...form.graph, kind: "full_rbf", sigmaMode: "median" },
    qaoa: { ...form.qaoa, p: 1 },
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

/** True when the features step can be left: features chosen and PCA settings valid. */
export function featuresStepValid(errors: FieldErrors): boolean {
  return !errors.features && !errors.pcaComponents;
}

/**
 * Client-side checks mirroring the contract's limits, read from /capabilities and the dataset
 * validation where they exist. The API checks again and must not trust these.
 */
export function validateForm(
  form: FormState, allFeatures: string[], capabilities: Capabilities | null, referenceColumn = REFERENCE_COLUMN,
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
      `QAOA needs at most ${qaoaMaxSamples(capabilities)} samples (one qubit per sample). ` +
      `Current: ${form.nSamples}. Reduce the subset or untick QAOA to run.`;
  }
  if (!isInt(form.subsetSeed) || form.subsetSeed < 0) errors.subsetSeed = "Seed must be a whole number ≥ 0.";

  if (form.reduction === "pca") {
    const maxK = Math.min(form.nSamples - 1, form.features.length);
    if (!isInt(form.pcaComponents) || form.pcaComponents < 1 || form.pcaComponents > maxK) {
      errors.pcaComponents = `PCA components must be from 1 to ${Math.max(maxK, 1)} for ${form.nSamples} samples and ${form.features.length} features.`;
    }
  }
  if (methods.length === 0) errors.methods = "Select at least one method.";
  if (!form.metrics.silhouette && !form.metrics.ari) errors.metrics = "Select at least one metric.";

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
export function serializeForm(form: FormState, allFeatures: string[]): SubmitRequest {
  const methods: MethodRequest[] = selectedMethods(form).map((method) => {
    if (method === "kmeans") {
      return { method, config: { n_init: form.kmeans.nInit, random_state: form.kmeans.randomState } };
    }
    if (method === "spectral") return { method, graph: graphPayload(form) };
    const q = form.qaoa;
    const isShotBudget = q.optimizationShots > 0;
    return {
      method,
      graph: graphPayload(form),
      config: { p: q.p, penalty: q.penalty, optimization_shots: q.optimizationShots, final_shots: q.finalShots, seed: q.seed },
      optimizer: { method: q.optimizer },
      budget: {
        max_objective_evaluations: q.maxEvaluations,
        max_shots: isShotBudget ? q.maxEvaluations * q.optimizationShots : 0,
      },
      initial_parameters: Array.from({ length: 2 * q.p }, () => q.initialAngle),
    };
  });
  const allSelected = form.features.length === allFeatures.length && allFeatures.every((f) => form.features.includes(f));
  return {
    dataset_id: form.datasetId,
    subset: { n_samples: form.nSamples, seed: form.subsetSeed },
    ...(allSelected ? {} : { features: allFeatures.filter((f) => form.features.includes(f)) }),
    preprocessing: { scaling: form.scaling, pca_components: form.reduction === "pca" ? form.pcaComponents : null },
    methods,
    evaluation: {
      metrics: (["silhouette", "ari"] as const).filter((m) => form.metrics[m]),
      space: "zscore_original_features",
    },
  };
}
