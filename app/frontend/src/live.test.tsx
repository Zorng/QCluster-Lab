// Issue #26 acceptance check, against a REAL backend. Opt-in: skipped unless both variables are set.
//
//   QCLUSTER_RESULTS_DIR=/tmp/qc-live .venv/bin/uvicorn qcluster_api.app:create_app --factory \
//     --app-dir app/backend --port 8765                                    # from the repository root
//   QCLUSTER_API_URL=http://127.0.0.1:8765/api/v1 QCLUSTER_RESULTS_DIR=/tmp/qc-live npm run test:live
//
// Saved studies (#65): start the backend with QCLUSTER_STUDIES_DIR=app/backend/tests/fixtures/studies/real
// and pass the same folder as QCLUSTER_STUDIES_DIR here; the second test opens every study in the UI.
//
// It clicks through the UI like a user (Small QAOA preset: K-Means, spectral and QAOA on 12 WDBC
// samples), then checks that what the UI submitted, received and shows agrees with the record files
// the backend saved: run IDs, configuration, assignments, metrics and every export.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "./App";
import { HttpApiClient } from "./api/httpClient";
import { EXPORT_FILES, type RunRecord, type StudyKind, type SubmitRequest } from "./api/types";

const url = process.env.QCLUSTER_API_URL;
const resultsDir = process.env.QCLUSTER_RESULTS_DIR;
const studiesDir = process.env.QCLUSTER_STUDIES_DIR;

describe.skipIf(!url || !resultsDir)("live UI against the FastAPI backend (#26)", () => {
  it("runs the Small QAOA preset through the UI; everything agrees with the backend's saved files", async () => {
    const api = new HttpApiClient(url!);
    const submit = vi.spyOn(api, "submitRuns");
    const user = userEvent.setup();
    render(<App api={api} pollIntervalMs={250} />);

    expect(await screen.findByText(/Live: runs execute on the backend/)).toBeInTheDocument();
    // Wait for the real validation: the Continue button is disabled until it has passed.
    await screen.findByText(/Validation passed/, {}, { timeout: 15000 });
    await user.click(screen.getByRole("button", { name: "Continue to features" }));
    await user.click(screen.getByRole("button", { name: "Continue to experiment" }));
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    await user.click(screen.getByRole("button", { name: "Run 3 experiments" }));
    await user.click(await screen.findByRole("button", { name: "Compare these 3 runs" }, { timeout: 120000 }));
    await screen.findByRole("heading", { name: "Comparison" });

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
    const table = screen.getByRole("table");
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
    await user.click(await screen.findByRole("button", { name: "Saved studies" }, { timeout: 15000 }));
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
    await user.click(screen.getByRole("button", { name: "Continue to features" }));
    await user.click(screen.getByRole("radio", { name: /Quantum-assisted PCA/ }));
    await user.click(screen.getByRole("button", { name: "Continue to experiment" }));
    await user.click(screen.getByRole("button", { name: "Run 2 experiments" }));                // K-Means + spectral
    await user.click(await screen.findByRole("button", { name: "Compare these 2 runs" }, { timeout: 120000 }));
    await screen.findByRole("heading", { name: "Comparison" });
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
