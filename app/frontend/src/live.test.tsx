// Issue #26 acceptance check, against a REAL backend. Opt-in: skipped unless both variables are set.
//
//   QCLUSTER_RESULTS_DIR=/tmp/qc-live .venv/bin/uvicorn qcluster_api.app:create_app --factory \
//     --app-dir app/backend --port 8765                                    # from the repository root
//   QCLUSTER_API_URL=http://127.0.0.1:8765/api/v1 QCLUSTER_RESULTS_DIR=/tmp/qc-live npm run test:live
//
// Saved studies (#65): start the backend with QCLUSTER_STUDIES_DIR=app/backend/tests/fixtures/studies/real
// and pass the same folder as QCLUSTER_STUDIES_DIR here; the second test opens every study in the UI.
//
// Browser storage and server cleanup (#76, #77): start a second backend with cleanup ON and a short sweep,
//   QCLUSTER_RESULTS_DIR=/tmp/qc-clean QCLUSTER_CLEANUP=1 QCLUSTER_CLEANUP_INTERVAL_SECONDS=1 \
//     .venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8001
// and pass QCLUSTER_CLEANUP_API_URL=http://127.0.0.1:8001/api/v1 QCLUSTER_CLEANUP_RESULTS_DIR=/tmp/qc-clean.
//
// It clicks through the UI like a user (Small QAOA preset: K-Means, spectral and QAOA on 12 WDBC
// samples), then checks that what the UI submitted, received and shows agrees with the record files
// the backend saved: run IDs, configuration, assignments, metrics and every export.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "./App";
import { continueTo, openHistory, toStage } from "./test/pipeline";
import { ApiError } from "./api/types";
import { ExperimentStore } from "./storage/experiments";
import { HttpApiClient } from "./api/httpClient";
import { EXPORT_FILES, type RunRecord, type StudyKind, type SubmitRequest, type SubmitResponse, type ZneRecord } from "./api/types";

const url = process.env.QCLUSTER_API_URL;
const resultsDir = process.env.QCLUSTER_RESULTS_DIR;
const studiesDir = process.env.QCLUSTER_STUDIES_DIR;
const cleanupUrl = process.env.QCLUSTER_CLEANUP_API_URL;
const cleanupDir = process.env.QCLUSTER_CLEANUP_RESULTS_DIR;

describe.skipIf(!url || !resultsDir)("live UI against the FastAPI backend (#26)", () => {
  it("runs the Small QAOA preset through the UI; everything agrees with the backend's saved files", async () => {
    const api = new HttpApiClient(url!);
    const submit = vi.spyOn(api, "submitRuns");
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);

    await user.click(screen.getByRole("button", { name: "Live" }));
    expect(screen.getByRole("note")).toHaveTextContent("Runs execute on the backend.");
    // Wait for the real validation: Continue is disabled until it has passed.
    await screen.findByText(/Validation passed/, {}, { timeout: 15000 });
    await toStage(user, "clustering");
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 3 experiments" }));
    // Grouped results: the comparison appears by itself once every run has finished.
    await screen.findByRole("heading", { name: "Comparison" }, { timeout: 120000 });

    // What the UI sent, what came back, and what the backend saved.
    expect(submit).toHaveBeenCalledTimes(1);
    const sent: SubmitRequest = submit.mock.calls[0][0];
    const response = await submit.mock.results[0].value;
    expect(response.runs.map((r: { method: string }) => r.method)).toEqual(["kmeans", "spectral", "qaoa"]);

    for (const run of response.runs as { method: string; run_id: string }[]) {
      const saved = JSON.parse(readFileSync(join(resultsDir!, run.run_id, "record.json"), "utf-8")) as RunRecord;
      const directory = (saved.outputs as unknown as { artifacts: { directory: string } }).artifacts.directory;
      const envelope = await api.getRun(run.run_id);

      // IDs: the ID reserved at submission names the saved record.
      expect(saved.run_id).toBe(run.run_id);
      expect(envelope.record.run_id).toBe(run.run_id);
      // The whole record, minus the server path the API removes.
      const { directory: _hidden, ...artifacts } = (saved.outputs as unknown as { artifacts: Record<string, unknown> }).artifacts;
      expect(envelope.record).toEqual({ ...saved, outputs: { ...saved.outputs, artifacts } });
      // Configuration: the subset and preprocessing the UI sent are the ones the run used.
      expect(saved.dataset.selection).toMatchObject({ n_samples: sent.subset.n_samples, seed: sent.subset.seed, labels_used: false });
      // Assignments and metrics.
      expect(envelope.record.outputs.solver?.labels).toEqual(saved.outputs.solver?.labels);
      expect(envelope.record.metrics).toEqual(saved.metrics);
      // Exports: identical to the runner's files, with only the server path removed.
      for (const file of EXPORT_FILES) {
        const exported = await (await api.exportFile(run.run_id, file)).text();
        expect(exported).not.toContain(directory);
        if (file !== "record.json") {
          const onDisk = readFileSync(join(resultsDir!, run.run_id, file), "utf-8");
          expect(exported).toBe(onDisk.split(JSON.stringify(directory).slice(1, -1)).join("").split(directory).join(""));
        }
      }
    }

    // What the comparison table shows is what the records say.
    const table = within(screen.getByRole("region", { name: "Comparison" })).getByRole("table");   // the runs list sits below it
    const silhouetteRow = within(table).getByRole("rowheader", { name: "Silhouette" }).closest("tr")!;
    for (const run of response.runs as { run_id: string }[]) {
      const value = (await api.getRun(run.run_id)).record.metrics.silhouette.value;
      expect(silhouetteRow.textContent).toContain(value === null ? "unavailable" : value.toFixed(3));
    }
  }, 180000);
});

describe.skipIf(!url || !studiesDir)("live saved studies against the FastAPI backend (#65)", () => {
  it("opens every saved study through the UI; statuses and files agree with the folder on disk", async () => {
    const api = new HttpApiClient(url!);
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);
    await user.click(await screen.findByRole("button", { name: "Experiment history" }, { timeout: 15000 }));
    await user.click(await screen.findByRole("tab", { name: "Saved studies" }));
    const kinds = await api.listStudies();
    const studies = kinds.flatMap((k) => k.studies.map((s) => ({ ...s, title: k.title })));
    expect(studies.length).toBeGreaterThan(0);
    for (const s of studies) {
      const section = await screen.findByRole("region", { name: s.title });
      const row = within(section).getAllByRole("row").find((r) => r.textContent?.includes(s.study_id))!;
      expect(row).toHaveTextContent(s.status);
      await user.click(within(row).getByRole("button", { name: /^View/ }));
      const detail = await api.getStudy(s.kind as StudyKind, s.study_id);
      await screen.findByRole("heading", { name: "Provenance and downloads" });
      expect(screen.getAllByText(detail.study_id, { selector: "code" }).length).toBeGreaterThan(0);
      expect(screen.getByRole("region", { name: "Provenance and downloads" })).toBeInTheDocument();
      // Every served table equals the file in the study folder (CSV is never rewritten).
      for (const artifact of detail.artifacts.filter((a) => a.path.endsWith(".csv") && !a.path.startsWith("runs/"))) {
        const served = await (await api.getStudyArtifact(detail.kind, detail.study_id, artifact.path)).text();
        expect(served).toBe(readFileSync(join(studiesDir!, detail.location, artifact.path), "utf-8"));
      }
      // Let every figure finish loading (an image or an error) before leaving the page.
      await waitFor(() => {
        for (const figure of document.querySelectorAll("figure")) {
          if (figure.querySelector("svg")) continue;                     // drawn, not loaded
          expect(figure.querySelector("img, [role=alert]") || figure.textContent?.includes("listed but missing")).toBeTruthy();
        }
      }, { timeout: 15000 });
      await user.click(screen.getByRole("button", { name: "Back to saved studies" }));
    }
  }, 180000);
});


describe.skipIf(!url || !resultsDir)("live quantum-assisted PCA through the UI (#72)", () => {
  it("submits the preset, shows the fit and its cost, and exports the fit record as saved", async () => {
    const api = new HttpApiClient(url!);
    const submit = vi.spyOn(api, "submitRuns");
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);
    await screen.findByText(/Validation passed/, {}, { timeout: 15000 });
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Quantum-assisted PCA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 2 experiments" }));                // K-Means + spectral
    await screen.findByRole("heading", { name: "Comparison" }, { timeout: 120000 });
    expect(submit.mock.calls[0][0].preprocessing).toMatchObject({ pca_method: "quantum", pca_components: 2 });

    const response = await submit.mock.results[0].value;
    const envelope = await api.getRun(response.runs[0].run_id);
    const fit = envelope.representation_fit!;
    expect(fit.available && fit.status).toBe("completed");
    const saved = readFileSync(join(resultsDir!, "fits", `${fit.representation_id}.json`), "utf-8");
    expect(JSON.parse(saved).fit_population.n_samples).toBe(569);
    // The other run reused the same fit.
    expect((await api.getRun(response.runs[1].run_id)).representation_fit!.representation_id).toBe(fit.representation_id);

    await user.click(screen.getAllByRole("button").find((b) => b.closest("th")?.textContent?.startsWith("K-Means"))!);
    await user.click(await screen.findByRole("tab", { name: "Representation" }));
    const view = screen.getByRole("region", { name: "Representation fit" });
    expect(view).toHaveTextContent(fit.representation_id);
    expect(view).toHaveTextContent((fit.resources!.discovery_shots ?? 0).toLocaleString("en-US"));
    const exported = await (await api.exportFile(envelope.run_id, "representation_fit.json")).text();
    expect(JSON.parse(exported)).toEqual(JSON.parse(saved));                             // the saved fit record itself
  }, 180000);
});

describe.skipIf(!url || !resultsDir)("live selected-feature PCA through the UI", () => {
  it("fits and exports both branches from the same two selected features", async () => {
    const api = new HttpApiClient(url!);
    const submit = vi.spyOn(api, "submitRuns");
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);

    await screen.findByText(/Validation passed/, {}, { timeout: 15000 });
    await user.click(screen.getByRole("button", { name: "Clear" }));
    const mean = within(screen.getByRole("group", { name: /^Mean$/ }));
    await user.click(mean.getByRole("checkbox", { name: /^radius$/i }));
    await user.click(mean.getByRole("checkbox", { name: /^texture$/i }));
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Compare classical and quantum-assisted PCA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));
    await screen.findByRole("heading", { name: "Clustering on each representation" }, { timeout: 30000 });

    expect(submit.mock.calls[0][0]).toMatchObject({
      features: ["mean_radius", "mean_texture"],
      preprocessing: { pca_method: "compare", pca_components: 1, quantum_pca: { preset: "wdbc_selected_features_v1" } },
    });
    const response: SubmitResponse = await submit.mock.results[0].value;
    const comparison = await api.getComparison(response.comparison_id);
    const measuredRun = comparison.runs.find((run) => run.representation === "quantum")!;
    const measured = await api.getRun(measuredRun.run_id);
    expect(measured.representation_fit).toMatchObject({
      status: "completed", feature_order: ["mean_radius", "mean_texture"],
      fit_population: { n_samples: 569, n_features: 2 }, resources: { tomography_settings: 3 },
    });
    expect(measured.representation_comparison).toMatchObject({ available: true, same_fit_input: true });
    const exported = await (await api.exportFile(measured.run_id, "representation_fit.json")).text();
    const fitId = measured.representation_fit!.representation_id;
    expect(JSON.parse(exported)).toEqual(JSON.parse(readFileSync(join(resultsDir!, "fits", `${fitId}.json`), "utf-8")));
  }, 60000);
});

describe.skipIf(!cleanupUrl)("live browser storage after server cleanup (#76, #77)", () => {
  it("saves the bundle, confirms receipt, survives the server deleting its copy, and reads with the backend gone", async () => {
    const api = new HttpApiClient(cleanupUrl!);
    const submit = vi.spyOn(api, "submitRuns");
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);
    await screen.findByText(/Validation passed/, {}, { timeout: 15000 });
    await toStage(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 2 experiments" }));                // K-Means + spectral
    await screen.findByText(/Saved in this browser; the server was told it may remove its copy/, {}, { timeout: 120000 });
    const response = await submit.mock.results[0].value;
    const comparisonId: string = response.comparison_id;
    const runIds: string[] = response.runs.map((r: { run_id: string }) => r.run_id);

    // The server removes its copy once the receipt is confirmed (cleanup ON, 1 s sweep).
    await waitFor(async () => {
      const gone = await api.getComparison(comparisonId).then(() => null, (error) => error);
      expect(gone).toBeInstanceOf(ApiError);
      expect((gone as ApiError).status).toBe(410);
      expect((gone as ApiError).body.details?.reason).toBe("received");
    }, { timeout: 15000, interval: 500 });
    if (cleanupDir) for (const id of runIds) expect(existsSync(join(cleanupDir, id))).toBe(false);
    await expect(api.getRun(runIds[0])).rejects.toMatchObject({ status: 410 });

    // Reopen the app with NO backend: the results come from IndexedDB.
    cleanup();
    const down = new HttpApiClient("http://127.0.0.1:9/api/v1");
    const again = userEvent.setup();
    render(<App api={down} pollIntervalMs={250} />);
    await openHistory(again, "Experiments");
    await again.click(within(await screen.findByRole("list", { name: "Experiments" })).getByRole("button", { name: /2 runs/ }));
    expect(await screen.findByRole("heading", { name: "Comparison" }, { timeout: 5000 })).toBeInTheDocument();
    expect(screen.getByText(/Readable without the server/)).toBeInTheDocument();

    // The stored copy is exactly what the server sent (records keep their run IDs and metrics).
    const store = await ExperimentStore.open("live");
    const bundle = (await store.bundle(comparisonId))!;
    expect(bundle.runs.map((r) => r.run_id)).toEqual(runIds);
    expect(bundle.complete).toBe(true);
    for (const run of bundle.runs) {
      expect(run.envelope!.record.metrics.silhouette.value).toEqual(expect.any(Number));
      expect(Object.keys(run.exports).sort()).toEqual(["input_features.csv", "record.csv", "summary.csv"]);
    }
    expect((await store.get(comparisonId))).toMatchObject({ status: "saved", receipt: "confirmed", job_token: null });
    store.close();
  }, 180000);
});

describe.skipIf(!url || !resultsDir)("live classical-versus-quantum PCA comparison through the UI (#78)", () => {
  it("submits a bounded comparison, shows both fits and the paired clustering, and saves both fits in the browser", async () => {
    const api = new HttpApiClient(url!);
    const submit = vi.spyOn(api, "submitRuns");
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);
    await screen.findByText(/Validation passed/, {}, { timeout: 15000 });
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Compare classical and quantum-assisted PCA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));             // K-Means + spectral, both branches
    const fits = await screen.findByRole("region", { name: "Representation comparison" }, { timeout: 120000 });
    expect(submit.mock.calls[0][0].preprocessing).toMatchObject({ pca_method: "compare", pca_components: 2 });

    const response = await submit.mock.results[0].value;
    const comparison = (await api.getComparison(response.comparison_id)) as unknown as { representation_comparison: { agreement: { subspace_agreement: number }; branches: Record<string, { representation_id: string }> } };
    const { agreement, branches } = comparison.representation_comparison;
    expect(within(fits).getByLabelText("Subspace agreement")).toHaveTextContent(agreement.subspace_agreement.toFixed(3));
    for (const branch of ["classical", "quantum"]) {
      const saved = JSON.parse(readFileSync(join(resultsDir!, "fits", `${branches[branch].representation_id}.json`), "utf-8"));
      expect(saved.fit_population.n_samples).toBe(569);
      expect(saved.branch).toBe(branch);
    }
    const runs = screen.getByRole("region", { name: "Clustering on each representation" });
    expect(within(runs).getAllByRole("rowheader").map((h) => h.textContent)).toEqual(["K-Means", "Spectral"]);
    await screen.findByText(/Saved in this browser/, {}, { timeout: 30000 });
    const store = await ExperimentStore.open("live");
    const bundle = (await store.bundle(response.comparison_id))!;
    expect(Object.keys(bundle.fits).sort()).toEqual([branches.classical.representation_id, branches.quantum.representation_id].sort());
    store.close();
  }, 180000);
});

describe.skipIf(!url || !resultsDir)("live ZNE controls (#84)", () => {
  it.each([4, 8])("checks a real %i-qubit diagnostic and its browser export against the saved numerical output", async (nSamples) => {
    const api = new HttpApiClient(url!);
    // Test the four-qubit source before expanding to the eight-sample WDBC subset.
    const graph = { kind: "full_rbf", sigma: "median_pairwise_distance" };
    const submitted = await api.submitRuns({ dataset_id: "wdbc", subset: { n_samples: nSamples, seed: 42 },
      preprocessing: { scaling: "zscore", pca_components: 2 }, evaluation: { metrics: ["silhouette", "ari"], space: "zscore_original_features" },
      methods: [{ method: "qaoa", graph, config: { p: 1, penalty: 1, optimization_shots: 0, final_shots: 1024, seed: 1234 },
                  optimizer: { method: "cobyla" }, budget: { max_objective_evaluations: 30, max_shots: 0 }, initial_parameters: [0.5, 0.5] }] },
      `live-zne-${nSamples}-${Date.now()}`);
    const sourceId = submitted.runs[0].run_id;
    await waitFor(async () => expect((await api.getRunStatus(sourceId)).state).toBe("completed"), { timeout: 120000, interval: 500 });
    const sourceFile = join(resultsDir!, sourceId, "record.json");
    const before = readFileSync(sourceFile, "utf-8");

    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);
    await openHistory(user, "All saved runs");
    const list = await screen.findByRole("region", { name: "Saved runs" }, { timeout: 15000 });
    const row = await waitFor(() => {
      const found = within(list).getAllByRole("row").find((r) => r.innerHTML.includes(sourceId.slice(4, 14)));
      expect(found).toBeDefined();
      return found!;
    });
    await user.click(within(row).getByRole("button", { name: /^View/ }));
    await user.click(await screen.findByRole("button", { name: "Apply ZNE" }));
    const repeats = screen.getByRole("spinbutton", { name: "Repeats" });
    await user.clear(repeats);
    await user.type(repeats, "5");
    expect(screen.getByText("30,720 shots planned in total")).toBeInTheDocument();
    const submitZne = vi.spyOn(api, "submitZne");
    // Keep the numerical file until it has been checked, then let the actual receipt trigger cleanup.
    const acknowledge = api.acknowledgeReceipt.bind(api);
    let releaseReceipt!: () => void;
    const holdReceipt = new Promise<void>((resolve) => { releaseReceipt = resolve; });
    vi.spyOn(api, "acknowledgeReceipt").mockImplementation(async (...args) => {
      await holdReceipt;
      return acknowledge(...args);
    });
    try {
      await user.click(screen.getByRole("button", { name: "Run ZNE diagnostic" }));
      const table = await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 120000 });
      const response = await submitZne.mock.results[0].value;
      const savedText = readFileSync(join(resultsDir!, response.diagnostic_id, "diagnostic.json"), "utf-8");
      const saved = JSON.parse(savedText) as ZneRecord;
      expect(saved.source_run_id).toBe(sourceId);
      expect(saved.sample_ids).toHaveLength(nSamples);
      expect(saved.reconstruction_check.passed).toBe(true);
      expect(screen.getByText(saved.outputs.exact_ideal_expectation!.toFixed(6))).toBeInTheDocument();
      for (const stats of saved.outputs.summary) {
        const cells = within(within(table).getByRole("rowheader", { name: stats.method }).closest("tr")!).getAllByRole("cell");
        expect(cells.slice(1, 4).map((c) => c.textContent)).toEqual([
          stats.bias!.toFixed(4), stats.variance!.toFixed(6), stats.rmse!.toFixed(4),
        ]);
        expect(stats.shots).toBe(5 * 3072);
      }
      const repeat = saved.outputs.repeats[0];
      const repeatRow = within(screen.getByRole("table", { name: "Sampled costs by repeat" }))
        .getByRole("rowheader", { name: String(repeat.seed) }).closest("tr")!;
      const estimates = within(repeatRow).getAllByRole("cell");
      repeat.samples.forEach((sample, i) => expect(estimates[i]).toHaveTextContent(sample.estimate!.toFixed(4)));
      expect(estimates.at(-1)).toHaveTextContent(repeat.zne!.toFixed(4));
      expect(readFileSync(sourceFile, "utf-8")).toBe(before);

      releaseReceipt();
      await screen.findByRole("button", { name: "Export ZNE bundle" }, { timeout: 30000 });
      if (cleanupUrl === url) {
        await waitFor(async () => {
          const gone = await api.getDiagnostic(response.diagnostic_id).catch((error) => error);
          expect(gone).toMatchObject({ status: 410 });
        }, { timeout: 15000, interval: 500 });
      }
      await openHistory(user, "Experiments");
      await user.click(within(await screen.findByRole("list", { name: "Experiments" })).getByRole("button", { name: /ZNE diagnostic/ }));
      const exportButton = await screen.findByRole("button", { name: "Export ZNE bundle" });
      const objectUrl = vi.spyOn(URL, "createObjectURL");
      vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
      await user.click(exportButton);
      await waitFor(() => expect(objectUrl).toHaveBeenCalled());
      const file = JSON.parse(await (objectUrl.mock.calls[0][0] as Blob).text());
      expect(JSON.parse(file.bundle_text).diagnostics[0].record).toEqual(saved);
      // Compare the raw integer spelling too: JavaScript numbers cannot hold unsigned 64-bit child seeds exactly.
      const childSeed = /"child_seed":\s*(\d+)/.exec(savedText)![1];
      expect(file.bundle_text).toMatch(new RegExp(`"child_seed":\\s*${childSeed}\\b`));
    } finally {
      releaseReceipt();
    }
  }, 240000);
});
