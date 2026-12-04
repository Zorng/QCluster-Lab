// Live ZNE diagnostics in the app (#83). Fixture mode replays diagnostics the REAL API computed from the
// fixture QAOA runs (scripts/export_zne_fixtures.py).
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { FixtureApiClient } from "../api/fixtureClient";
import zneJson from "../fixtures/zne_diagnostics.json";
import runsJson from "../fixtures/runs.json";
import { ApiError, type RunEnvelope, type ZneRecord } from "../api/types";
import { ExperimentStore, validateBundle } from "../storage/experiments";
import { continueTo, openHistory, toStage } from "../test/pipeline";
import { DiagnosticView } from "./Zne";

const saved = (zneJson as unknown as { by_source: Record<string, ZneRecord> }).by_source;
const SOURCE = "run-b05007d47f5b4025b56a10972713d1cc";                 // 8-sample noise-study QAOA run
const BIG = (runsJson as unknown as RunEnvelope[]).find((r) => r.method === "qaoa" && r.record.sample_ids.length === 12)!.run_id;

function setup(api = new FixtureApiClient({ delayMs: 0 })) {
  const user = userEvent.setup();
  render(<App api={api} pollIntervalMs={5} />);
  return { api, user };
}

async function openSavedRun(user: ReturnType<typeof userEvent.setup>, idPart: string) {
  await openHistory(user, "All saved runs");
  const list = await screen.findByRole("region", { name: "Saved runs" });
  await waitFor(() => expect(within(list).getAllByRole("row").length).toBeGreaterThan(5));
  const row = within(list).getAllByRole("row").find((r) => r.innerHTML.includes(idPart))!;
  await user.click(within(row).getByRole("button", { name: /^View/ }));
  await user.click(await screen.findByRole("tab", { name: "ZNE" }));
}

describe("ZNE diagnostics (#83)", () => {
  it("runs on an eligible QAOA run, shows unmitigated vs ZNE at equal shots, and saves the diagnostic in the browser", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitZne");
    await openSavedRun(user, SOURCE.slice(4, 14));
    expect(screen.getByText(/Equal shots per repeat for both estimates \(3,072\)/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Run ZNE diagnostic" }));
    expect(submit).toHaveBeenCalledWith({ source_run_id: SOURCE, repeats: 30 }, expect.any(String));

    const table = await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 3000 });
    const record = saved[SOURCE];
    const rows = Object.fromEntries(record.outputs.summary.map((r) => [r.method, r]));
    expect(within(table).getByRole("rowheader", { name: "ZNE" }).closest("tr")).toHaveTextContent(rows.ZNE.rmse!.toFixed(4));
    expect(within(table).getByRole("rowheader", { name: "Unmitigated" }).closest("tr")).toHaveTextContent(rows.Unmitigated.shots.toLocaleString("en-US"));
    expect(rows.ZNE.shots).toBe(rows.Unmitigated.shots);                                          // equal budgets
    expect(screen.getByText(/Rebuilt circuit matches the run's exact cost/)).toBeInTheDocument();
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
    await user.click(within(screen.getByRole("list", { name: "Experiments" })).getByRole("button", { name: /1 run/ }));
    expect(await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 3000 })).toBeInTheDocument();
  }, 20000);

  it("explains why a run cannot be diagnosed, before anything is sent", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitZne");
    await openSavedRun(user, BIG.slice(4, 14));                                                // a 12-sample QAOA run
    expect(screen.getByRole("button", { name: "Run ZNE diagnostic" })).toBeDisabled();
    expect(document.getElementById("zne-blocked")).toHaveTextContent("This run has 12 samples (qubits); the noisy simulator supports at most 8.");
    const repeats = screen.getByRole("spinbutton", { name: "Repeats" });
    await user.clear(repeats);
    await user.type(repeats, "31");
    expect(screen.getByRole("button", { name: "Run ZNE diagnostic" })).toBeDisabled();
    expect(submit).not.toHaveBeenCalled();
  });

  it("sends the copy saved in the browser when the server no longer has the source run", async () => {
    const { api, user } = setup();
    // Run the noise study so this browser saves the source run's bundle.
    await toStage(user, "clustering");
    await user.click(screen.getByRole("button", { name: /Noise study/ }));
    await user.click(screen.getByRole("button", { name: /Use angles from the latest optimized QAOA run/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));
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
    await openSavedRun(user, source!.slice(4, 14));
    await user.click(screen.getByRole("button", { name: "Run ZNE diagnostic" }));
    await screen.findByRole("table", { name: "Unmitigated versus ZNE" }, { timeout: 3000 });
    expect(submit).toHaveBeenCalledTimes(2);
    const retry = submit.mock.calls[1][0];
    expect(retry.source_bundle?.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.parse(retry.source_bundle!.text).runs.some((r: { run_id: string }) => r.run_id === source)).toBe(true);
  }, 20000);

  it("shows a reconstruction mismatch and failed scales as failures", () => {
    const base = Object.values(saved)[0];
    const failed: ZneRecord = { ...base, status: "failed", failure_reason: "reconstruction mismatch: …",
      reconstruction_check: { ...base.reconstruction_check, checked: true, passed: false, source_ideal_expectation: 1, rebuilt_ideal_expectation: 2 } };
    render(<DiagnosticView record={failed} />);
    expect(screen.getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText(/does NOT match the run's exact cost/)).toBeInTheDocument();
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
