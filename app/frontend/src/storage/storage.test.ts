// Browser-owned history (#76) against the receipt protocol of #77, using the fixture server (which
// issues job tokens, bundles with digests and receipts) and an in-memory IndexedDB per test.
import { FixtureApiClient } from "../api/fixtureClient";
import { ApiError, type ApiClient, type SubmitRequest } from "../api/types";
import { defaultForm, serializeForm } from "../state/form";
import { sha256Hex } from "./digest";
import { BundleError, ExperimentStore, validateBundle } from "./experiments";
import { bundleClient, migrateLegacy, needsSync, newEntry, syncExperiment } from "./sync";

const features = Array.from({ length: 30 }, (_, i) => `f${i}`);

async function submitted(api = new FixtureApiClient({ delayMs: 0 })) {
  const store = await ExperimentStore.open("fixture");
  const data = (await api.validateDataset("wdbc")).features.map((f) => f.name);
  const request: SubmitRequest = serializeForm({ ...defaultForm(data), methods: { kmeans: true, spectral: true, qaoa: false } }, data);
  const response = await api.submitRuns(request, "key-1");
  const entry = newEntry({ comparison_id: response.comparison_id, mode: "fixture", submitted_at: new Date().toISOString(),
                           summary: [["Runs", "2"]], run_count: response.runs.length, job_token: response.job_token! });
  await store.put(entry);
  return { api, store, entry, id: response.comparison_id };
}

/** Sync until saved and acknowledged (the fixture replay needs a few status polls to finish). */
async function untilSettled(api: ApiClient, store: ExperimentStore, id: string) {
  for (let i = 0; i < 20; i++) {
    const entry = (await store.get(id))!;
    if (!needsSync(entry)) return entry;
    await syncExperiment(api, store, entry);
  }
  return (await store.get(id))!;
}

describe("browser-owned experiment history (#76)", () => {
  it("saves the complete bundle transactionally, then acknowledges it once", async () => {
    const { api, store, id, entry: first } = await submitted();
    const ack = vi.spyOn(api, "acknowledgeReceipt");
    const entry = await untilSettled(api, store, id);
    expect(entry).toMatchObject({ status: "saved", receipt: "confirmed", job_token: null, last_error: null, demonstration: true });
    expect(ack).toHaveBeenCalledTimes(1);
    const bundle = (await store.bundle(id))!;
    expect(bundle.runs.map((r) => r.method)).toEqual(["kmeans", "spectral"]);
    expect(bundle.runs.every((r) => r.envelope?.record && r.exports["summary.csv"])).toBe(true);
    // A repeated acknowledgement (a retry after a lost answer) is harmless: answered as a duplicate.
    expect(await api.acknowledgeReceipt(id, first.job_token!, entry.bundle_sha256!)).toMatchObject({ duplicate: true });
    await expect(api.acknowledgeReceipt(id, "fixture-guess", entry.bundle_sha256!)).rejects.toMatchObject({ status: 403 });
  });

  it("stays readable and exportable after a reload with the server gone", async () => {
    const { api, store, id } = await submitted();
    await untilSettled(api, store, id);
    store.close();
    const reopened = await ExperimentStore.open("fixture");                    // a new page load
    const dead = { ...api, mode: "fixture" as const,
                   getRun: () => Promise.reject(new Error("offline")), exportFile: () => Promise.reject(new Error("offline")),
                   getComparison: () => Promise.reject(new Error("offline")) } as unknown as ApiClient;
    const offline = bundleClient((await reopened.bundle(id))!, dead);
    const comparison = await offline.getComparison(id);
    expect(comparison.runs.every((r) => r.state === "completed")).toBe(true);
    const run = await offline.getRun(comparison.runs[0].run_id);
    expect(run.record.run_id).toBe(comparison.runs[0].run_id);
    expect(JSON.parse(await (await offline.exportFile(run.run_id, "record.json")).text())).toEqual(run.record);
    expect(await (await offline.exportFile(run.run_id, "summary.csv")).text()).toMatch(/run_id/);
  });

  it("never saves or acknowledges an interrupted or altered download", async () => {
    const { api, store, id } = await submitted();
    const ack = vi.spyOn(api, "acknowledgeReceipt");
    const real = api.getBundle.bind(api);
    vi.spyOn(api, "getBundle").mockImplementation(async (cid, token) => {
      const full = await real(cid, token);
      return { text: full.text.slice(0, full.text.length / 2), sha256: full.sha256 };   // cut off half-way
    });
    for (let i = 0; i < 10; i++) await syncExperiment(api, store, (await store.get(id))!);
    const entry = (await store.get(id))!;
    expect(entry.status).toBe("pending");
    expect(entry.last_error).toMatch(/incomplete or altered/);
    expect(await store.bundle(id)).toBeNull();
    expect(ack).not.toHaveBeenCalled();
    vi.mocked(api.getBundle).mockRestore();                                     // retry: the same flow, from the start
    expect(await untilSettled(api, store, id)).toMatchObject({ status: "saved", receipt: "confirmed" });
  });

  it("reports a storage failure (quota) and does not confirm receipt", async () => {
    const { api, store, id } = await submitted();
    const ack = vi.spyOn(api, "acknowledgeReceipt");
    vi.spyOn(store, "saveBundle").mockRejectedValue(Object.assign(new DOMException("full", "QuotaExceededError")));
    for (let i = 0; i < 10; i++) await syncExperiment(api, store, (await store.get(id))!);
    const entry = (await store.get(id))!;
    expect(entry.status).toBe("pending");
    expect(entry.last_error).toMatch(/full|Quota/i);
    expect(ack).not.toHaveBeenCalled();
  });

  it("keeps the saved copy when the acknowledgement fails, and retries only the acknowledgement", async () => {
    const { api, store, id } = await submitted();
    const getBundle = vi.spyOn(api, "getBundle");
    vi.spyOn(api, "acknowledgeReceipt").mockRejectedValueOnce(new Error("Cannot reach the API"));
    let entry = await untilSettled(api, store, id);
    // The first acknowledgement failed; a later sync retried just that.
    expect(entry).toMatchObject({ status: "saved", receipt: "confirmed" });
    expect(getBundle).toHaveBeenCalledTimes(1);
    entry = (await store.get(id))!;
    expect(needsSync(entry)).toBe(false);
  });

  it("resumes a pending job after the tab was closed, without resubmitting", async () => {
    const { api, store, id } = await submitted();
    const submit = vi.spyOn(api, "submitRuns");
    store.close();
    const reopened = await ExperimentStore.open("fixture");
    expect((await reopened.get(id))!.job_token).toMatch(/^fixture-/);           // the job reference survived
    expect(await untilSettled(api, reopened, id)).toMatchObject({ status: "saved" });
    expect(submit).not.toHaveBeenCalled();
  });

  it("explains expired or missing server results instead of inventing them", async () => {
    const { api, store, id } = await submitted();
    vi.spyOn(api, "getComparison").mockRejectedValue(new ApiError(410, { code: "results_removed", message: "gone",
      details: { reason: "expired" } }));
    const entry = await syncExperiment(api, store, (await store.get(id))!);
    expect(entry).toMatchObject({ status: "unavailable", job_token: null });
    expect(entry.unavailable_reason).toMatch(/retention period ended/);
    expect(await store.bundle(id)).toBeNull();
  });

  it("rejects bundles that are not what they claim", async () => {
    const valid = { kind: "qcluster_result_bundle", bundle_version: 1, api_version: "1", comparison_id: "cmp-1", submitted_at: null,
                    finished_at: null, complete: false, fits: {},
                    runs: [{ run_id: `run-${"a".repeat(32)}`, method: "kmeans", noise: null, optimizer: null, state: "failed",
                             error: "x", submitted_at: null, started_at: null, finished_at: null, envelope: null, exports: {} }] };
    expect(validateBundle(valid, "cmp-1").complete).toBe(false);
    expect(() => validateBundle({ ...valid, bundle_version: 2 })).toThrow(/bundle_version 2/);
    expect(() => validateBundle(valid, "cmp-2")).toThrow(/belongs to cmp-1/);
    expect(() => validateBundle({ ...valid, complete: true })).toThrow(/complete/);
    expect(() => validateBundle({ ...valid, runs: [{ ...valid.runs[0], state: "running" }] })).toThrow(/not finished/);
    expect(() => validateBundle({ ...valid, runs: [valid.runs[0], valid.runs[0]] })).toThrow(/twice/);
  });

  it("exports, re-imports, refuses a conflicting or damaged file, and deletes explicitly", async () => {
    const { api, store, id } = await submitted();
    await untilSettled(api, store, id);
    const file = await store.exportExperiment(id);
    expect(file).not.toMatch(/fixture-[0-9a-f-]{8}/);                           // the job token is never exported
    expect(await store.importExperiment(file, "copy.json")).toMatchObject({ status: "already_present" });

    await store.remove(id);
    expect(await store.get(id)).toBeUndefined();
    expect(await store.bundle(id)).toBeNull();
    const imported = await store.importExperiment(file, "copy.json");
    expect(imported).toMatchObject({ status: "imported", entry: { origin: "imported", status: "saved", provenance: { file_name: "copy.json" } } });
    expect((await store.bundle(id))!.comparison_id).toBe(id);

    const parsed = JSON.parse(file);
    const other = JSON.stringify({ ...parsed, bundle_text: parsed.bundle_text.replace("kmeans", "kmeanz") });
    await expect(store.importExperiment(other, "edited.json")).rejects.toThrow(/damaged/);
    const changed = parsed.bundle_text.replace(/"api_version":"1"/, '"api_version":"1 "');
    const conflicting = JSON.stringify({ ...parsed, bundle_text: changed, bundle_sha256: await sha256Hex(changed) });
    await expect(store.importExperiment(conflicting, "other.json")).rejects.toThrow(/already stored here. Nothing was replaced/);
    await expect(store.importExperiment("{}", "x.json")).rejects.toBeInstanceOf(BundleError);
    const live = await ExperimentStore.open("live");
    await expect(live.importExperiment(file, "copy.json")).rejects.toThrow(/demonstration \(fixture\) results/);
  });

  it("keeps demonstrations and real runs in separate databases", async () => {
    const { store, id } = await submitted();
    const live = await ExperimentStore.open("live");
    expect(await live.get(id)).toBeUndefined();
    expect((await store.get(id))!.demonstration).toBe(true);
  });

  it("imports the pre-#76 list once, and reports results the server no longer has", async () => {
    const live = await ExperimentStore.open("live");
    const legacy = [{ comparison_id: "cmp-old", submitted_at: "2026-12-01T00:00:00Z", mode: "live" as const, summary: [["Runs", "1"]] as [string, string][], run_count: 1 }];
    expect(await migrateLegacy(live, legacy)).toBe(1);
    expect(await migrateLegacy(live, legacy)).toBe(0);                          // never duplicated
    const server = { mode: "live", getComparison: () => Promise.reject(new ApiError(404, { code: "comparison_not_found", message: "No comparison" })) } as unknown as ApiClient;
    const entry = await syncExperiment(server, live, (await live.get("cmp-old"))!);
    expect(entry).toMatchObject({ status: "unavailable", origin: "migrated" });
    expect(entry.unavailable_reason).toMatch(/no record of this experiment/);
  });

  it("says when browser storage is unavailable", async () => {
    await expect(ExperimentStore.open("live", null)).rejects.toThrow();
    const broken = { open: () => { throw new DOMException("denied", "SecurityError"); } } as unknown as IDBFactory;
    await expect(ExperimentStore.open("live", broken)).rejects.toThrow(/unavailable/);
  });
});

it("serializes defaults for the helpers above", () => {
  expect(serializeForm(defaultForm(features), features).subset.n_samples).toBe(40);
});
