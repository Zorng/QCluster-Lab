// @vitest-environment node
import { apiMode } from ".";
import { HttpApiClient } from "./httpClient";
import { ApiError } from "./types";

type Call = { url: string; init?: RequestInit };

function fakeFetch(responses: (Response | Error)[]) {
  const calls: Call[] = [];
  const fetchImpl = async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const next = responses.shift();
    if (!next) throw new Error("no more fake responses");
    if (next instanceof Error) throw next;
    return next;
  };
  return { calls, fetchImpl };
}

const json = (body: unknown, init: ResponseInit = {}) =>
  new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" }, ...init });

describe("HttpApiClient (#26)", () => {
  it("sends the contract's requests: JSON bodies and the Idempotency-Key header", async () => {
    const { calls, fetchImpl } = fakeFetch([json({ comparison_id: "cmp-1", runs: [] }, { status: 202 }), json({ valid: true })]);
    const api = new HttpApiClient("/api/v1/", fetchImpl);
    expect(api.mode).toBe("live");
    const request = { dataset_id: "wdbc", subset: { n_samples: 8, seed: 1 }, preprocessing: { scaling: "zscore", pca_components: 2 },
      methods: [{ method: "kmeans" as const }], evaluation: { metrics: ["silhouette"], space: "zscore_original_features" } };
    await api.submitRuns(request as never, "key-123");
    expect(calls[0].url).toBe("/api/v1/runs");
    expect(calls[0].init?.method).toBe("POST");
    expect((calls[0].init?.headers as Record<string, string>)["Idempotency-Key"]).toBe("key-123");
    expect(JSON.parse(calls[0].init?.body as string)).toEqual(request);
    await api.validateDataset("wdbc");
    expect(JSON.parse(calls[1].init?.body as string)).toEqual({ dataset_id: "wdbc" });
  });

  it("turns the contract's error shape into ApiError with status, code and field", async () => {
    const { fetchImpl } = fakeFetch([json({ error: { code: "limit_exceeded", message: "QAOA needs at most 20 samples",
      field: "subset.n_samples", limit: 20, value: 40 } }, { status: 422 })]);
    const error = await new HttpApiClient("/api/v1", fetchImpl).getCapabilities().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 422, body: { code: "limit_exceeded", field: "subset.n_samples", limit: 20 } });
  });

  it("explains a backend that is not running, and keeps unreachable-server errors out of ApiError", async () => {
    const { fetchImpl } = fakeFetch([
      new Response("<html>Bad Gateway</html>", { status: 502, statusText: "Bad Gateway" }),
      new TypeError("fetch failed"),
    ]);
    const api = new HttpApiClient("/api/v1", fetchImpl);
    const gateway = await api.listDatasets().catch((e) => e);
    expect(gateway).toMatchObject({ status: 502, body: { code: "backend_unavailable" } });
    expect(gateway.body.message).toMatch(/uvicorn qcluster_api\.app:create_app/);
    // Unreachable: a plain Error, so App keeps the same Idempotency-Key when the user retries.
    const offline = await api.listDatasets().catch((e) => e);
    expect(offline).not.toBeInstanceOf(ApiError);
    expect(offline.message).toMatch(/Cannot reach the API at \/api\/v1 \(fetch failed\)/);
  });

  it("unwraps datasets, follows X-Next-Cursor pages and downloads exports as blobs", async () => {
    const { calls, fetchImpl } = fakeFetch([
      json({ datasets: [{ dataset_id: "wdbc", name: "WDBC", license: "CC BY 4.0", n_rows: 569 }] }),
      json([{ run_id: "run-a" }], { headers: { "X-Next-Cursor": "500" } }),
      json([{ run_id: "run-b" }]),
      new Response("run_id,status\n", { status: 200, headers: { "Content-Type": "text/csv" } }),
    ]);
    const api = new HttpApiClient("http://127.0.0.1:8000/api/v1", fetchImpl);
    expect((await api.listDatasets()).map((d) => d.dataset_id)).toEqual(["wdbc"]);
    expect((await api.listRuns()).map((r) => r.run_id)).toEqual(["run-a", "run-b"]);
    expect(calls[1].url).toBe("http://127.0.0.1:8000/api/v1/runs?limit=500");
    expect(calls[2].url).toBe("http://127.0.0.1:8000/api/v1/runs?limit=500&cursor=500");
    const blob = await api.exportFile("run-x", "summary.csv");
    expect(await blob.text()).toBe("run_id,status\n");
    expect(calls[3].url).toBe("http://127.0.0.1:8000/api/v1/runs/run-x/exports/summary.csv");
  });

  it("is chosen only in live mode", () => {
    expect(apiMode({ MODE: "development" })).toBe("fixture");
    expect(apiMode({ MODE: "live" })).toBe("live");
    expect(apiMode({ MODE: "production", VITE_API_MODE: "live" })).toBe("live");
  });
});
