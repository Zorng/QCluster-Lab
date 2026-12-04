// Live ZNE diagnostics in the app (#83). Fixture mode replays diagnostics the REAL API computed from the
// fixture QAOA runs (scripts/export_zne_fixtures.py).
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { FixtureApiClient } from "../api/fixtureClient";
import zneJson from "../fixtures/zne_diagnostics.json";
import runsJson from "../fixtures/runs.json";
import { ApiError, type Diagnostic, type RunEnvelope, type ZneRecord } from "../api/types";
import { ExperimentStore, validateBundle } from "../storage/experiments";
import { continueTo, openHistory, toStage } from "../test/pipeline";
import { DiagnosticProgress } from "./Zne";
import { DiagnosticView } from "./ZneResult";

const saved = (zneJson as unknown as { by_source: Record<string, ZneRecord> }).by_source;
const SOURCE = "run-b05007d47f5b4025b56a10972713d1cc";                 // 8-sample noise-study QAOA run
const BIG = (runsJson as unknown as RunEnvelope[]).find((r) => r.method === "qaoa" && r.record.sample_ids.length === 12)!.run_id;

function setup(api = new FixtureApiClient({ delayMs: 0 })) {
  const user = userEvent.setup();
  render(<App api={api} pollIntervalMs={5} />);
  return { api, user };
}

async function openSavedRun(user: ReturnType<typeof userEvent.setup>, idPart: string, enterFromAction = false) {
  await openHistory(user, "All saved runs");
  const list = await screen.findByRole("region", { name: "Saved runs" });
  await waitFor(() => expect(within(list).getAllByRole("row").length).toBeGreaterThan(5));
  const row = within(list).getAllByRole("row").find((r) => r.innerHTML.includes(idPart))!;
  await user.click(within(row).getByRole("button", { name: /^View/ }));
  await user.click(await screen.findByRole(enterFromAction ? "button" : "tab", { name: enterFromAction ? "Apply ZNE" : "ZNE" }));
}

describe("ZNE diagnostics (#83)", () => {
  it("runs on an eligible QAOA run, shows unmitigated vs ZNE at equal shots, and saves the diagnostic in the browser", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitZne");
    await openSavedRun(user, SOURCE.slice(4, 14), true);
    expect(screen.getByText(/3,072 per repeat for each estimate/)).toBeInTheDocument();
    expect(screen.getByText("184,320 shots planned in total")).toBeInTheDocument();
    expect(screen.getByText(/Readout noise is off/)).toBeInTheDocument();
    expect(screen.getByText(/Fixture replay · shows a previously computed diagnostic/)).toBeInTheDocument();
    expect(submit).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Replay ZNE diagnostic" }));
    expect(submit).toHaveBeenCalledWith({ source_run_id: SOURCE, repeats: 30 }, expect.any(String));

    const table = await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 3000 });
    const record = saved[SOURCE];
    const rows = Object.fromEntries(record.outputs.summary.map((r) => [r.method, r]));
    expect(within(table).getByRole("rowheader", { name: "ZNE" }).closest("tr")).toHaveTextContent(rows.ZNE.rmse!.toFixed(4));
    expect(within(table).getByRole("rowheader", { name: "Unmitigated" }).closest("tr")).toHaveTextContent(rows.Unmitigated.shots.toLocaleString("en-US"));
    expect(rows.ZNE.shots).toBe(rows.Unmitigated.shots);                                          // equal budgets
    expect(screen.getByText(/Rebuilt circuit matches the source run’s exact ideal cost/)).toBeInTheDocument();
    const repeats = screen.getByRole("table", { name: "Sampled costs by repeat" });
    const first = within(repeats).getByRole("rowheader", { name: String(record.outputs.repeats[0].seed) }).closest("tr")!;
    expect(within(first).getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
      ...record.outputs.repeats[0].samples.map((sample) => `${sample.estimate!.toFixed(4)}${sample.shots.toLocaleString("en-US")} / ${sample.planned_shots.toLocaleString("en-US")} shots`),
      record.outputs.repeats[0].zne!.toFixed(4),
    ]);
    expect(screen.getByRole("table", { name: "Circuit stages" })).toHaveTextContent("Gate noise × 5");
    expect(screen.getByText("Simulator executions").nextSibling).toHaveTextContent("4");
    expect(screen.getAllByRole("img", { name: /^RMSE, (Unmitigated|ZNE)/ })).toHaveLength(2);

    // Saved in the browser like any experiment, and readable from the history.
    await waitFor(async () => {
      const store = await ExperimentStore.open("fixture");
      const [entry] = await store.list();
      expect(entry).toMatchObject({ status: "saved", receipt: "confirmed" });
      const bundle = (await store.bundle(entry.comparison_id))!;
      expect(bundle.runs).toEqual([]);
      expect(bundle.diagnostics![0].record!.diagnostic_id).toBe(record.diagnostic_id);
      store.close();
    }, { timeout: 4000 });
    await openHistory(user, "Experiments");
    await user.click(within(screen.getByRole("list", { name: "Experiments" })).getByRole("button", { name: /ZNE diagnostic/ }));
    expect(await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 3000 })).toBeInTheDocument();
  }, 20000);

  it("explains why a run cannot be diagnosed, before anything is sent", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitZne");
    await openSavedRun(user, BIG.slice(4, 14));                                                // a 12-sample QAOA run
    expect(screen.queryByRole("button", { name: "Apply ZNE" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Replay ZNE diagnostic" })).toBeDisabled();
    expect(screen.getByText(/This run has 12 samples \(qubits\)/)).toBeInTheDocument();
    const repeats = screen.getByRole("spinbutton", { name: "Repeats" });
    await user.clear(repeats);
    await user.type(repeats, "31");
    expect(screen.getByRole("button", { name: "Replay ZNE diagnostic" })).toBeDisabled();
    expect(submit).not.toHaveBeenCalled();
  });

  it("requires the live diagnostic capability even if saved ZNE studies exist", async () => {
    const api = new FixtureApiClient({ delayMs: 0 });
    const capabilities = await api.getCapabilities();
    vi.spyOn(api, "getCapabilities").mockResolvedValue({ ...capabilities,
      options: capabilities.options.filter((o) => o.area !== "execution" || o.id !== "zne") });
    const { user } = setup(api);
    await openSavedRun(user, SOURCE.slice(4, 14));
    expect(screen.queryByRole("button", { name: "Apply ZNE" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Replay ZNE diagnostic" })).toBeDisabled();
    expect(screen.getByText(/diagnostics are not available on this server/)).toBeInTheDocument();
  });

  it("explains missing sources and reuses the submission key after a connection loss", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitZne")
      .mockRejectedValueOnce(new Error("Cannot reach the API"))
      .mockRejectedValueOnce(new ApiError(410, { code: "source_removed", message: "Source expired" }));
    await openSavedRun(user, SOURCE.slice(4, 14), true);
    const button = screen.getByRole("button", { name: "Replay ZNE diagnostic" });
    await user.click(button);
    expect(await screen.findByText(/Could not start the diagnostic: Cannot reach the API/)).toBeInTheDocument();
    await user.click(button);
    expect(await screen.findByText(/this browser has no saved copy/)).toBeInTheDocument();
    expect(submit.mock.calls[1][1]).toBe(submit.mock.calls[0][1]);
  });

  it("sends the copy saved in the browser when the server no longer has the source run", async () => {
    const { api, user } = setup();
    // Run the noise study so this browser saves the source run's bundle.
    await toStage(user, "clustering");
    await user.click(screen.getByRole("button", { name: /Noise study/ }));
    await user.click(screen.getByRole("button", { name: /Use angles from the latest optimized QAOA run/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 1 experiment" }));
    await screen.findByText(/Saved in this browser/, {}, { timeout: 4000 });
    const store = await ExperimentStore.open("fixture");
    const sourceBundle = (await store.list()).length && await store.bundle((await store.list())[0].comparison_id);
    const source = sourceBundle ? sourceBundle.runs.find((r) => saved[r.run_id])?.run_id : undefined;
    store.close();
    expect(source).toBeTruthy();

    const real = api.submitZne.bind(api);
    const submit = vi.spyOn(api, "submitZne")
      .mockRejectedValueOnce(new ApiError(410, { code: "source_removed", message: "The server no longer holds this run" }))
      .mockImplementation(real);
    await openHistory(user, "Experiments");
    await user.click(within(screen.getByRole("list", { name: "Experiments" })).getByRole("button", { name: /1 run/ }));
    await user.click(await screen.findByRole("button", { name: /^View QAOA/ }));
    await user.click(await screen.findByRole("button", { name: "Apply ZNE" }));
    await user.click(screen.getByRole("button", { name: "Replay ZNE diagnostic" }));
    await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 3000 });
    expect(submit).toHaveBeenCalledTimes(2);
    const retry = submit.mock.calls[1][0];
    expect(retry.source_bundle?.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.parse(retry.source_bundle!.text).runs.some((r: { run_id: string }) => r.run_id === source)).toBe(true);

    const response = await submit.mock.results[1].value;
    await waitFor(async () => {
      const history = await ExperimentStore.open("fixture");
      try {
        const entry = await history.get(response.comparison_id);
        expect(entry).toMatchObject({ status: "saved", last_error: null });
      } finally { history.close(); }
    }, { timeout: 6000 });
    const exportButton = await screen.findByRole("button", { name: "Export ZNE bundle" }, { timeout: 3000 });
    const createUrl = vi.spyOn(URL, "createObjectURL");
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    await user.click(exportButton);
    await waitFor(() => expect(createUrl).toHaveBeenCalled());
    const exported = JSON.parse(await (createUrl.mock.calls[0][0] as Blob).text());
    expect(JSON.parse(exported.bundle_text).diagnostics[0].source_run_id).toBe(source);

    // Both records remain navigable even after the server stops serving them.
    vi.spyOn(api, "getRun").mockRejectedValue(new Error("Offline"));
    vi.spyOn(api, "getDiagnostic").mockRejectedValue(new Error("Offline"));
    await openHistory(user, "Experiments");
    await user.click(within(screen.getByRole("list", { name: "Experiments" })).getByRole("button", { name: /ZNE diagnostic/ }));
    await user.click(await screen.findByRole("button", { name: new RegExp(source!) }));
    expect(await screen.findByRole("button", { name: "Back to ZNE diagnostic" })).toBeInTheDocument();
    expect(await screen.findByRole("tab", { name: "QAOA" })).toBeInTheDocument();
  }, 20000);

  it("shows a reconstruction mismatch and failed scales as failures", () => {
    const base = Object.values(saved)[0];
    const failed: ZneRecord = { ...base, status: "failed", failure_reason: "reconstruction mismatch: …",
      reconstruction_check: { ...base.reconstruction_check, checked: true, passed: false, source_ideal_expectation: 1, rebuilt_ideal_expectation: 2 } };
    render(<DiagnosticView record={failed} mode="live" />);
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText(/differs from the source run’s exact ideal cost/)).toBeInTheDocument();
  });

  it("shows incomplete scales, keeps available repeat values, and omits variance for a single pair", () => {
    const base = saved[SOURCE];
    const [complete, other] = base.outputs.repeats;
    const partial: ZneRecord = { ...base, status: "partial", failure_reason: "Scale 5 failed for one repeat",
      outputs: { ...base.outputs,
        repeats: [complete, { ...other, zne: null, zne_reason: "Incomplete three-scale estimate", samples: other.samples.map((sample) =>
          sample.method === "ZNE" && sample.scale === 5 ? { ...sample, status: "failed", reason: "Simulator failed", estimate: null, shots: 0 } : sample) }],
        summary: base.outputs.summary.map((row) => ({ ...row, paired: 1, variance: null, rmse: row.method === "ZNE" ? 1 : 0.5 })),
      } };
    render(<DiagnosticView record={partial} mode="live" />);
    expect(screen.getByText("Partly completed")).toBeInTheDocument();
    expect(screen.getByText(/variance is unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/RMSE is .* higher/)).toBeInTheDocument();
    const repeats = screen.getByRole("table", { name: "Sampled costs by repeat" });
    expect(within(repeats).getByText("0 / 1,024 shots")).toBeInTheDocument();
    expect(within(repeats).getByText(/Simulator failed/)).toBeInTheDocument();
    expect(within(repeats).getByText("Incomplete three-scale estimate")).toBeInTheDocument();
  });

  it("displays server status, then explains a terminal failure without a result record", async () => {
    const api = new FixtureApiClient({ delayMs: 0 });
    const job = { run_id: "zne-example", diagnostic_id: "zne-example", source_run_id: SOURCE,
      comparison_id: "cmp-example", method: "zne_diagnostic", state: "queued", stage: null,
      record: null, submitted_at: null, started_at: null, finished_at: null } satisfies Diagnostic;
    const user = userEvent.setup();
    vi.spyOn(api, "getDiagnostic")
      .mockRejectedValueOnce(new Error("Cannot reach the API"))
      .mockResolvedValueOnce(job)
      .mockResolvedValueOnce({ ...job, state: "running", stage: "simulation" })
      .mockResolvedValue({ ...job, state: "failed", error: "Source could not be rebuilt" });
    render(<DiagnosticProgress api={api} diagnosticId={job.diagnostic_id} pollMs={100} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the API");
    await user.click(screen.getByRole("button", { name: "Retry status check" }));
    expect(await screen.findByText(/Diagnostic .*: queued/)).toBeInTheDocument();
    expect(await screen.findByText(/Diagnostic .*: running · simulation/)).toBeInTheDocument();
    expect(await screen.findByRole("alert")).toHaveTextContent("Source could not be rebuilt");
  });

  it("validates diagnostics inside stored bundles", () => {
    const record = Object.values(saved)[0];
    const bundle = { kind: "qcluster_result_bundle", bundle_version: 1, api_version: "1", comparison_id: "cmp-1", submitted_at: null,
                     finished_at: null, complete: true, runs: [], fits: {},
                     diagnostics: [{ diagnostic_id: record.diagnostic_id, source_run_id: record.source_run_id, state: "completed",
                                     error: null, submitted_at: null, started_at: null, finished_at: null, record }] };
    expect(validateBundle(bundle, "cmp-1").diagnostics).toHaveLength(1);
    expect(() => validateBundle({ ...bundle, diagnostics: [{ ...bundle.diagnostics[0], source_run_id: "run-other" }] })).toThrow(/another diagnostic/);
    expect(() => validateBundle({ ...bundle, diagnostics: [] })).toThrow(/no runs/);
  });
});
