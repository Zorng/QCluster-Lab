import capabilitiesJson from "../fixtures/capabilities.json";
import validationJson from "../fixtures/dataset_validation.json";
import type { Capabilities, DatasetValidation } from "../api/types";
import { REFERENCE_COLUMN, applyPreset, defaultForm, serializeForm, validateForm } from "./form";

const capabilities = capabilitiesJson as Capabilities;
const features = (validationJson as Record<string, DatasetValidation>).wdbc.features.map((f) => f.name);

describe("serializeForm", () => {
  it("produces the contract body and omits features when all are selected", () => {
    const body = serializeForm(defaultForm(features), features);
    expect(body).toEqual({
      dataset_id: "wdbc",
      subset: { n_samples: 40, seed: 42 },
      preprocessing: { scaling: "zscore", pca_components: 2 },
      methods: [
        { method: "kmeans", config: { n_init: 10, random_state: 42 } },
        { method: "spectral", graph: { kind: "knn_rbf", sigma: "median_pairwise_distance", n_neighbors: 10, symmetrization: "union" } },
      ],
      evaluation: { metrics: ["silhouette", "ari"], space: "zscore_original_features" },
    });
    expect(body).not.toHaveProperty("features");
  });

  it("lists chosen features in source order and sends null PCA when reduction is off", () => {
    const form = { ...defaultForm(features), features: [features[5], features[0]], reduction: "none" as const };
    const body = serializeForm(form, features);
    expect(body.features).toEqual([features[0], features[5]]);
    expect(body.preprocessing.pca_components).toBeNull();
  });

  it("serializes a QAOA entry with one gamma and beta per layer", () => {
    let form = applyPreset(defaultForm(features), "small_qaoa");
    form = { ...form, qaoa: { ...form.qaoa, p: 2, optimizationShots: 100, maxEvaluations: 50 } };
    const qaoa = serializeForm(form, features).methods.find((m) => m.method === "qaoa")!;
    expect(qaoa).toEqual({
      method: "qaoa",
      graph: { kind: "full_rbf", sigma: "median_pairwise_distance" },
      config: { p: 2, penalty: 1, optimization_shots: 100, final_shots: 1024, seed: 1234 },
      optimizer: { method: "cobyla" },
      budget: { max_objective_evaluations: 50, max_shots: 5000 },
      initial_parameters: [0.2, 0.2, 0.2, 0.2],
    });
  });

  it("never serializes the reference column", () => {
    const body = serializeForm(defaultForm(features), features);
    expect(JSON.stringify(body)).not.toContain(REFERENCE_COLUMN);
  });
});

describe("validateForm", () => {
  const valid = defaultForm(features);

  it("accepts both presets", () => {
    expect(validateForm(valid, features, capabilities)).toEqual({});
    expect(validateForm(applyPreset(valid, "small_qaoa"), features, capabilities)).toEqual({});
  });

  it("blocks QAOA above the qubit limit with the reason", () => {
    const form = { ...valid, methods: { kmeans: true, spectral: true, qaoa: true }, nSamples: 40 };
    expect(validateForm(form, features, capabilities).nSamples).toMatch(/at most 20 samples \(one qubit per sample\)/);
    expect(validateForm({ ...form, nSamples: 20 }, features, capabilities).nSamples).toBeUndefined();
  });

  it("rejects the diagnosis as a feature", () => {
    const errors = validateForm({ ...valid, features: [...features, REFERENCE_COLUMN] }, features, capabilities);
    expect(errors.features).toMatch(/evaluation only/);
  });

  it("checks PCA components, neighbours, methods and metrics", () => {
    expect(validateForm({ ...valid, nSamples: 8, pcaComponents: 8 }, features, capabilities).pcaComponents).toMatch(/1 to 7/);
    expect(validateForm({ ...valid, nSamples: 8 }, features, capabilities).nNeighbors).toMatch(/1 to 7/);
    expect(validateForm({ ...valid, methods: { kmeans: false, spectral: false, qaoa: false } }, features, capabilities).methods).toBeTruthy();
    expect(validateForm({ ...valid, metrics: { silhouette: false, ari: false } }, features, capabilities).metrics).toBeTruthy();
    expect(validateForm({ ...valid, features: [] }, features, capabilities).features).toBeTruthy();
  });

  it("checks QAOA settings only when QAOA is selected", () => {
    const bad = { ...valid, qaoa: { ...valid.qaoa, p: 0, finalShots: 0 } };
    expect(validateForm(bad, features, capabilities)).toEqual({});
    const withQaoa = { ...applyPreset(bad, "small_qaoa"), qaoa: { ...bad.qaoa, p: 0, finalShots: 0 } };
    const errors = validateForm(withQaoa, features, capabilities);
    expect(errors.qaoaP).toBeTruthy();
    expect(errors.qaoaFinalShots).toBeTruthy();
  });
});

describe("review fixes", () => {
  const valid = defaultForm(features);

  it("requires a reproducible K-Means seed", () => {
    expect(validateForm({ ...valid, kmeans: { ...valid.kmeans, randomState: Number.NaN } }, features, capabilities).kmeansRandomState)
      .toMatch(/reproduced/);
    expect(validateForm({ ...valid, kmeans: { ...valid.kmeans, randomState: -1 } }, features, capabilities).kmeansRandomState).toBeTruthy();
  });

  it("presets never select a method the server marks unavailable", () => {
    const planned = {
      ...capabilities,
      options: capabilities.options.map((o) => (o.id === "qaoa" ? { ...o, status: "planned" as const } : o)),
    };
    expect(applyPreset(valid, "small_qaoa", planned).methods).toEqual({ kmeans: true, spectral: true, qaoa: false });
    expect(applyPreset(valid, "small_qaoa", capabilities).methods.qaoa).toBe(true);
  });
});
