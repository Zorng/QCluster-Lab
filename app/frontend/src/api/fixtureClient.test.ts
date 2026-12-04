// @vitest-environment node
// API tests render nothing, so they run in Node, whose Blob has text().
import validationJson from "../fixtures/dataset_validation.json";
import { defaultForm, applyPreset, serializeForm } from "../state/form";
import { FixtureApiClient } from "./fixtureClient";
import { ApiError, type DatasetValidation } from "./types";

const features = (validationJson as Record<string, DatasetValidation>).wdbc.features.map((f) => f.name);
const qaoaRequest = () => serializeForm(applyPreset(defaultForm(features), "small_qaoa"), features);

async function expectApiError(promise: Promise<unknown>, status: number, code: string) {
  const error = await promise.then(() => null, (e: unknown) => e);
  expect(error).toBeInstanceOf(ApiError);
  expect((error as ApiError).status).toBe(status);
  expect((error as ApiError).body.code).toBe(code);
  return error as ApiError;
}

describe("FixtureApiClient", () => {
  let api: FixtureApiClient;
  beforeEach(() => { api = new FixtureApiClient({ delayMs: 0 }); });

  it("validates the prepared dataset and reports a failing one with row and column", async () => {
    const good = await api.validateDataset("wdbc");
    expect(good.valid).toBe(true);
    expect(good.n_rows).toBe(569);
    expect(good.reference?.role).toBe("evaluation_only");
    const bad = await api.validateDataset("wdbc-missing-value-demo");
    expect(bad.valid).toBe(false);
    expect(bad.problems[0]).toMatchObject({ row: 17, column: "mean_texture", code: "missing_value" });
    await expectApiError(api.validateDataset("nope"), 404, "dataset_not_found");
  });

  it("returns one run per requested method and walks each through queued, running and its saved outcome", async () => {
    const response = await api.submitRuns(qaoaRequest(), "key-1");
    expect(response.runs.map((r) => r.method).sort()).toEqual(["kmeans", "qaoa", "spectral"]);
    const states = [];
    for (let i = 0; i < 4; i++) states.push((await api.getComparison(response.comparison_id)).runs.map((r) => r.state));
    expect(states[0]).toEqual(["queued", "queued", "queued"]);
    expect(states[1]).toEqual(["running", "running", "running"]);
    expect(states[2]).toEqual(["completed", "completed", "completed"]);
    expect(states[3]).toEqual(states[2]);
  });

  it("returns saved records with their run ID and no server path, even while a replay is queued", async () => {
    const { runs } = await api.submitRuns(qaoaRequest(), "key-2");
    const envelope = await api.getRun(runs[0].run_id);
    expect(envelope.record.run_id).toBe(runs[0].run_id);
    expect(envelope.record.outputs.artifacts).not.toHaveProperty("directory");
    expect(envelope.links["record.json"]).toBe(`/api/v1/runs/${runs[0].run_id}/exports/record.json`);
  });

  it("replays each submitted comparison independently, and status reports that comparison", async () => {
    const first = await api.submitRuns(qaoaRequest(), "a");
    await api.getComparison(first.comparison_id);
    await api.getComparison(first.comparison_id);
    expect((await api.getComparison(first.comparison_id)).runs.every((r) => r.state === "completed")).toBe(true);
    const second = await api.submitRuns({ ...qaoaRequest(), subset: { n_samples: 12, seed: 1 } }, "b");
    expect((await api.getComparison(first.comparison_id)).runs.every((r) => r.state === "completed")).toBe(true);
    expect((await api.getComparison(second.comparison_id)).runs[0].state).toBe("queued");
    const status = await api.getRunStatus(second.runs[0].run_id);
    expect(status.comparison_id).toBe(second.comparison_id);
    expect(status.submitted_at).not.toBeNull();
  });

  it("reuses the response for a repeated idempotency key and rejects the key with another body", async () => {
    const first = await api.submitRuns(qaoaRequest(), "same");
    expect(await api.submitRuns(qaoaRequest(), "same")).toEqual(first);
    await expectApiError(api.submitRuns({ ...qaoaRequest(), subset: { n_samples: 10, seed: 1 } }, "same"), 409, "idempotency_conflict");
  });

  it("re-checks limits and label separation like the backend must", async () => {
    const tooBig = { ...qaoaRequest(), subset: { n_samples: 40, seed: 0 } };
    const error = await expectApiError(api.submitRuns(tooBig, "k3"), 422, "limit_exceeded");
    expect(error.body).toMatchObject({ field: "subset.n_samples", limit: 20, value: 40 });
    await expectApiError(api.submitRuns({ ...qaoaRequest(), features: ["diagnosis"] }, "k4"), 422, "reference_column_as_feature");
    await expectApiError(api.submitRuns({ ...qaoaRequest(), features: ["shoe_size"] }, "k5"), 422, "unknown_feature");
    await expectApiError(api.submitRuns({ ...qaoaRequest(), dataset_id: "wdbc-missing-value-demo" }, "k6"), 422, "invalid_field");
  });

  it("keeps unavailable values null with reasons, and invalid and failed records as such", async () => {
    const rows = await api.listRuns();
    const failed = rows.find((r) => r.status === "failed")!;
    expect(failed.metric_ari).toBeNull();
    expect(failed.metric_ari_reason).toBe("not_configured");
    const invalid = rows.find((r) => r.status === "completed" && r.valid === false)!;
    expect(invalid.reason).toBe("only_one_nonempty_group");
    const kmeans = await api.getRun(rows.find((r) => r.method === "kmeans")!.run_id);
    expect(kmeans.record.resources.training.objective_evaluations).toBeNull();
    expect(kmeans.record.resources.unavailable.training).toMatch(/scikit-learn/);
  });

  it("serves all four exports with the run ID and no server paths", async () => {
    const [row] = await api.listRuns();
    const json = JSON.parse(await (await api.exportFile(row.run_id, "record.json")).text());
    expect(json.run_id).toBe(row.run_id);
    for (const file of ["record.csv", "summary.csv", "input_features.csv"] as const) {
      const text = await (await api.exportFile(row.run_id, file)).text();
      expect(text.length).toBeGreaterThan(0);
      expect(text).not.toMatch(/\/(Users|home|private|tmp|var)\//);
    }
    expect(await (await api.exportFile(row.run_id, "summary.csv")).text()).toContain(row.run_id);
  });

  it("lists every saved run with its method, newest first", async () => {
    const rows = await api.listRuns();
    const finished = await Promise.all(rows.map(async (r) => (await api.getRun(r.run_id)).record.timing));
    const times = finished.map((t) => t.finished_at_utc!);
    expect([...times].sort().reverse()).toEqual(times);
    const methods = new Set(rows.map((r) => r.method));
    expect(methods).toEqual(new Set(["kmeans", "spectral", "qaoa", "fixture"]));
  });
});

describe("FixtureApiClient noise (#49)", () => {
  const api = new FixtureApiClient({ delayMs: 0 });
  const base = () => ({ ...qaoaRequest(), subset: { n_samples: 8, seed: 4801 } });
  const qaoaEntry = (noise: { gate: boolean; readout: boolean } | null) => ({
    method: "qaoa" as const, config: { p: 1 }, parameters: [0.3, 0.4], noise,
  });

  it("rejects noise with an optimizer or above the 8-sample limit", async () => {
    const withOptimizer = { ...base(), methods: [{ ...qaoaEntry({ gate: true, readout: false }), parameters: undefined, optimizer: { method: "cobyla" } }] };
    await expectApiError(api.submitRuns(withOptimizer, "n1"), 422, "noise_requires_frozen_angles");
    // Readout noise may be optimized (#55), but fixture mode has no saved run trained under noise: it says so.
    const readoutTrained = { ...base(), methods: [{ ...qaoaEntry({ gate: false, readout: true }), parameters: undefined,
      optimizer: { method: "cobyla" }, budget: { max_objective_evaluations: 10, max_shots: 0 }, initial_parameters: [0.2, 0.2] }] };
    const refused = await api.submitRuns(readoutTrained, "n1b").catch((e) => e);
    expect(refused.body).toMatchObject({ code: "no_fixture_example", message: expect.stringMatching(/QAOA \(COBYLA optimizer, readout noise\)/) });
    const tooMany = { ...base(), subset: { n_samples: 12, seed: 0 }, methods: [qaoaEntry({ gate: true, readout: false })] };
    await expectApiError(api.submitRuns(tooMany, "n2"), 422, "limit_exceeded");
  });

  it("refuses, naming the entries, what the saved examples cannot replay (never an empty or partial comparison)", async () => {
    const mixed = { ...base(), methods: [{ method: "kmeans" as const, config: { n_init: 10, random_state: 42 } }, qaoaEntry({ gate: true, readout: false })] };
    const error = await api.submitRuns(mixed, "n4").catch((e) => e);
    expect(error).toMatchObject({ status: 422, body: { code: "no_fixture_example" } });
    expect(error.body.message).toMatch(/no saved example for: kmeans\. The saved noise study has only frozen-angle QAOA runs on its own subset/);

    const one = new FixtureApiClient({ delayMs: 0, scenario: "one" });
    const noise = await one.submitRuns({ ...base(), methods: [qaoaEntry({ gate: true, readout: true })] }, "n5").catch((e) => e);
    expect(noise.body.message).toBe("Fixture mode has no saved example for: QAOA (gate + readout noise, frozen angles). This data set has no saved noise study. The live API would run it.");
  });

  it("replays the paired noise study, each entry with the matching noise models", async () => {
    const request = { ...base(), methods: [qaoaEntry(null), qaoaEntry({ gate: true, readout: false }),
      qaoaEntry({ gate: false, readout: true }), qaoaEntry({ gate: true, readout: true })] };
    const { runs } = await api.submitRuns(request, "n3");
    const envelopes = await Promise.all(runs.map((r) => api.getRun(r.run_id)));
    const flags = envelopes.map((e) => e.record.configuration.execution?.noise);
    expect(flags.map((n) => [!!n?.gate, !!n?.readout])).toEqual([[false, false], [true, false], [false, true], [true, true]]);
    const source = new Set(envelopes.map((e) => e.record.configuration.parameters?.source_run_id));
    expect(source.size).toBe(1);                                        // same frozen angles for every condition
    const exact = envelopes.map((e) => e.record.outputs.qaoa!.exact_probability_expectation!.value);
    expect(exact[1]).toBeGreaterThan(exact[0]);                         // gate noise raises the expected cost here
  });
});

describe("FixtureApiClient optimizers (#26 follow-up)", () => {
  const api = new FixtureApiClient({ delayMs: 0 });
  const optimized = (method: string, noise: { gate: boolean; readout: boolean } | null = null) => ({
    method: "qaoa" as const, config: { p: 1 }, optimizer: { method }, budget: { max_objective_evaluations: 80, max_shots: 0 },
    initial_parameters: [0.2, 0.2], noise,
  });
  const request = (methods: ReturnType<typeof optimized>[]) => ({ ...qaoaRequest(), subset: { n_samples: 8, seed: 4801 }, methods });

  it("replays one real Notebook 16 run per optimizer, labelled by optimizer", async () => {
    const { runs } = await api.submitRuns(request([optimized("cobyla"), optimized("spsa"), optimized("adam")]), "o1");
    const statuses = await Promise.all(runs.map((r) => api.getRunStatus(r.run_id)));
    expect(statuses.map((s) => s.optimizer)).toEqual(["cobyla", "spsa", "adam"]);
    const records = await Promise.all(runs.map((r) => api.getRun(r.run_id)));
    expect(records.map((r) => r.record.configuration.optimizer?.method)).toEqual(["cobyla", "spsa", "adam"]);
    expect(new Set(records.map((r) => JSON.stringify(r.record.sample_ids))).size).toBe(1);        // matched subset
  });

  it("refuses an optimizer and noise combination it has no saved run for", async () => {
    const refused = await api.submitRuns(request([optimized("spsa", { gate: false, readout: true })]), "o2").catch((e) => e);
    expect(refused.body.message).toMatch(/no saved example for: QAOA \(SPSA optimizer, readout noise\)\. The saved optimizer comparison/);
  });
});
