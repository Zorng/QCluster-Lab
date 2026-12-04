import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "./App";
import { FixtureApiClient } from "./api/fixtureClient";
import { continueTo, openHistory, toStage } from "./test/pipeline";

function setup() {
  const api = new FixtureApiClient({ delayMs: 0 });
  const user = userEvent.setup();
  render(<App api={api} pollIntervalMs={5} />);
  return { api, user };
}

const toExperiment = (user: ReturnType<typeof userEvent.setup>) => toStage(user, "clustering");
const continueBlocked = () => document.getElementById("continue-blocked");

describe("App in fixture mode", () => {
  it("labels fixture mode and simulation with compact indicators that expand", async () => {
    const { user } = setup();
    expect(screen.queryByRole("note")).not.toBeInTheDocument();                   // no large banner
    await user.click(screen.getByRole("button", { name: "Fixture" }));
    expect(screen.getByRole("note")).toHaveTextContent("Nothing is executed.");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("note")).not.toBeInTheDocument();
    await user.click(await screen.findByRole("button", { name: "Simulation" }));
    expect(screen.getByRole("note")).toHaveTextContent("No quantum hardware.");
  });

  it("shows validation, offers CSV upload only as planned, and blocks a failing dataset", async () => {
    const { user } = setup();
    expect(await screen.findByText(/Validation passed/)).toBeInTheDocument();
    expect(screen.getByText(/Only used to score results afterwards/)).toBeInTheDocument();
    expect(screen.getByText("Verified")).toBeInTheDocument();                       // the file check, in words
    expect(screen.getByRole("radio", { name: /Upload CSV/ })).toBeDisabled();
    await user.click(screen.getByRole("radio", { name: /missing value/ }));
    expect(await screen.findByText(/Validation failed/)).toBeInTheDocument();
    expect(screen.getByText(/Row 17/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue to preprocessing" })).toBeDisabled();
    expect(continueBlocked()).toHaveTextContent("the dataset failed validation.");
  });

  it("never offers the diagnosis as a feature, and offers quantum-assisted PCA as the server supports it (#71)", async () => {
    const { user } = setup();
    await screen.findByText(/Validation passed/);
    expect(screen.getByRole("heading", { name: "Features (30 of 30 selected)" })).toBeInTheDocument();   // part of Data
    expect(screen.queryByRole("checkbox", { name: /diagnosis/i })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.getAllByText("Select at least one feature.").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Continue to preprocessing" })).toBeDisabled();
    expect(continueBlocked()).toHaveTextContent("Select at least one feature.");
    await user.click(screen.getByRole("button", { name: "Select all" }));
    await continueTo(user, "representation");
    expect(screen.getByRole("radio", { name: /Quantum-assisted PCA/ })).toBeEnabled();
  });

  it("names the noise limit beside Run and offers the Noise study preset", async () => {
    const { user } = setup();
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));          // 12 samples
    await user.click(screen.getByRole("radio", { name: /^Gate noise/ }));
    await user.click(screen.getByRole("radio", { name: "Frozen angles" }));
    // Flagged in Clustering, before Review & run: Continue says why, and the shortcut is offered here.
    expect(continueBlocked()).toHaveTextContent("Gate noise supports up to 8 samples (density-matrix simulation). You selected 12.");
    await user.click(screen.getByRole("button", { name: /Use the Noise study preset/ }));
    expect((screen.getByRole("spinbutton", { name: "Samples" }) as HTMLInputElement).value).toBe("8");
    expect(continueBlocked()).toBeNull();
  });

  it("keeps full-precision frozen angles", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Noise study/ }));
    const gamma = screen.getByRole("spinbutton", { name: "γ0" });
    await user.clear(gamma);
    await user.type(gamma, "0.6175685558025638");
    expect(gamma).toBeValid();                                                     // no step rounding / browser error
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 1 experiment" }));
    expect(submit.mock.calls[0][0].methods[0].parameters![0]).toBe(0.6175685558025638);
  });

  it("blocks QAOA over the qubit limit before anything is sent", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("checkbox", { name: /QAOA/ }));
    // The limit shows as soon as QAOA is chosen, beside the method itself.
    expect(screen.getByText(/Up to 20 samples; noise conditions up to 8\. Your subset has 40\./)).toBeInTheDocument();
    const next = screen.getByRole("button", { name: "Continue to review" });
    expect(next).toBeDisabled();
    expect(document.getElementById(next.getAttribute("aria-describedby")!)!)
      .toHaveTextContent("Continue is disabled: QAOA supports up to 20 samples (one qubit per sample). You selected 40.");
    await user.clear(screen.getByRole("spinbutton", { name: "Samples" }));
    await user.type(screen.getByRole("spinbutton", { name: "Samples" }), "12");
    expect(next).toBeEnabled();
    await continueTo(user, "review");
    expect(screen.getByRole("button", { name: "Run 3 experiments" })).toBeEnabled();
    expect(submit).not.toHaveBeenCalled();
  });

  it("runs the small QAOA preset end to end, submitting once, and shows honest results", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    await continueTo(user, "review");
    // The review lists every stage and every run before anything is sent.
    expect(screen.getByRole("heading", { name: "Runs to queue (3)" })).toBeInTheDocument();
    expect(screen.getByText("QAOA · COBYLA optimizer · Ideal")).toBeInTheDocument();
    const run = screen.getByRole("button", { name: "Run 3 experiments" });
    await user.dblClick(run);

    expect(await screen.findByRole("heading", { name: "Runs in this experiment" })).toBeInTheDocument();
    expect(submit).toHaveBeenCalledTimes(1);
    const body = submit.mock.calls[0][0];
    expect(body.subset).toEqual({ n_samples: 12, seed: 42 });
    expect(body.methods.map((m) => m.method)).toEqual(["kmeans", "spectral", "qaoa"]);
    expect(submit.mock.calls[0][1]).toMatch(/.+/);

    // Grouped: the comparison appears first once every run has finished, K-Means → spectral → QAOA.
    const comparison = await screen.findByRole("heading", { name: "Comparison" }, { timeout: 3000 });
    expect(comparison.compareDocumentPosition(screen.getByRole("heading", { name: "Runs in this experiment" })) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByText(/Never averaged/)).toBeInTheDocument();
    const heads = [...comparison.closest("section")!.querySelectorAll("thead th")].slice(1).map((th) => th.textContent ?? "");
    expect(heads.map((h) => h.split(/[A-Z][a-z]+$|run-|[0-9a-f]{8}/)[0].slice(0, 6))).toEqual(["K-Mean", "Spectr", "QAOACO"]);

    await screen.findByText(/Saved in this browser/, {}, { timeout: 4000 });            // the table is not swapped mid-click
    const qaoaLink = screen.getAllByRole("button").find((b) => b.closest("th")?.textContent?.startsWith("QAOA"))!;
    await user.click(qaoaLink);
    expect(await screen.findByText(/Ideal simulation/)).toBeInTheDocument();
    expect(screen.getByText(/hardware: no/)).toBeInTheDocument();
    expect(screen.getByText(/estimates the expectation; not the answer’s cost/)).toBeInTheDocument();
    expect(screen.getByText(/Not the clustering representation/)).toBeInTheDocument();
    expect(screen.getByText(/labels used for selection: false/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Back to the comparison" }));
    expect(await screen.findByRole("heading", { name: "Comparison" })).toBeInTheDocument();
    // The experiment is in the history, grouped.
    await openHistory(user, "Experiments");
    await user.click(within(screen.getByRole("list", { name: "Experiments" })).getByRole("button", { name: /3 runs/ }));
    expect(await screen.findByRole("heading", { name: "Comparison" }, { timeout: 3000 })).toBeInTheDocument();
  });

  it("runs the noise study: one condition (gate noise) at frozen angles copied from an optimized run (#49)", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Noise study/ }));
    expect(screen.getByRole("radio", { name: /^Gate noise/ })).toBeChecked();
    // A single choice: picking another condition replaces it.
    await user.click(screen.getByRole("radio", { name: /^Readout noise/ }));
    expect(screen.getByRole("radio", { name: /^Gate noise/ })).not.toBeChecked();
    await user.click(screen.getByRole("radio", { name: /^Gate noise/ }));
    await user.click(screen.getByRole("button", { name: /Use angles from the latest optimized QAOA run/ }));
    expect(await screen.findByText(/Copied 2 angles from/)).toBeInTheDocument();
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 1 experiment" }));

    const body = submit.mock.calls[0][0];
    expect(body.subset.n_samples).toBe(8);
    expect(body.methods.map((m) => m.noise)).toEqual([{ gate: true, readout: false }]);
    expect(body.methods[0].parameter_source_run_id).toBeTruthy();
    expect(await screen.findByText(/Noisy simulation, gate noise/, {}, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByText("Exact expected cost under the configured noise")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Noise" })).toBeInTheDocument();
    expect(screen.getByText(/after each one-qubit gate/)).toBeInTheDocument();
  });

  it("draws the simulated circuit of a QAOA run, and settings change how numbers are shown", async () => {
    const { user } = setup();
    await openHistory(user, "All saved runs");
    const saved = await screen.findByRole("region", { name: "Saved runs" });
    await waitFor(() => expect(within(saved).getAllByRole("row").length).toBeGreaterThan(5));
    const qaoaRow = within(saved).getAllByRole("row").find((r) => r.textContent?.startsWith("QAOA"))!;
    await user.click(within(qaoaRow).getByRole("button", { name: /^View/ }));
    await user.click(await screen.findByRole("tab", { name: "Circuit" }));
    expect(screen.getByRole("img", { name: /QAOA circuit: \d+ qubits/ })).toBeInTheDocument();
    expect(screen.getByText(/Operations as a table/)).toBeInTheDocument();
    const silhouette = screen.getByText("Silhouette").parentElement!;
    expect(silhouette.textContent).toMatch(/\d\.\d{3}(?!\d)/);

    await user.click(screen.getByRole("button", { name: "Settings" }));
    await user.click(screen.getByRole("radio", { name: "0.12" }));
    await user.click(screen.getByRole("radio", { name: "Dark" }));
    expect(document.documentElement).toHaveClass("dark");
    await user.click(screen.getByRole("button", { name: "Experiment history" }));          // back to the list, same tab
    const again = await screen.findByRole("region", { name: "Saved runs" });
    await waitFor(() => expect(within(again).getAllByRole("row").length).toBeGreaterThan(5));
    expect(within(again).getAllByRole("row").find((r) => r.textContent?.startsWith("QAOA"))!.textContent).toMatch(/\d\.\d{2}(?!\d)/);
    document.documentElement.classList.remove("dark");
    localStorage.clear();
  });

  it("lists saved runs including failed and invalid ones, with unavailable metrics explained", async () => {
    const { user } = setup();
    await openHistory(user, "All saved runs");
    const saved = await screen.findByRole("region", { name: "Saved runs" });
    await waitFor(() => expect(within(saved).getAllByRole("row").length).toBeGreaterThan(8));
    expect(within(saved).getByText("failed", { exact: true }).closest("tr")).toHaveTextContent("failed");
    expect(within(saved).getByText(/completed but invalid/)).toBeInTheDocument();

    const failedRow = within(saved).getByText("failed", { exact: true }).closest("tr")!;
    await user.click(within(failedRow).getByRole("button", { name: /^View/ }));
    expect(await screen.findByText(/Failure: fixture_solver_failure/)).toBeInTheDocument();
    expect(screen.getByText(/No clusters: the run returned no partition/)).toBeInTheDocument();
    expect(screen.getAllByText(/not configured/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Synthetic fixture run/)).toBeInTheDocument();
  });

  it("flags downstream stages for review when an upstream choice changes, without touching results", async () => {
    const { user } = setup();
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 3 experiments" }));
    await screen.findByRole("heading", { name: "Comparison" }, { timeout: 3000 });

    // Go back to Preprocessing from the stepper and change the scaling.
    await user.click(screen.getByRole("button", { name: /Preprocessing \(complete\)/ }));
    await user.click(screen.getByRole("radio", { name: /range/ }));
    expect(screen.getByRole("button", { name: /^Representation \(needs review\)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Clustering \(needs review\)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Preprocessing \(current step\)/ })).toBeInTheDocument();

    // Review blocks Run until the flagged stages are confirmed again.
    await user.click(screen.getByRole("button", { name: /Review & run \(/ }));
    expect(screen.getByRole("button", { name: "Run 3 experiments" })).toBeDisabled();
    expect(document.getElementById("run-blocked")).toHaveTextContent("Review Representation, Clustering");

    // The completed results are unchanged and say so.
    await user.click(screen.getByRole("button", { name: /Results \(/ }));
    expect(await screen.findByText(/You have changed settings since this run; the results are unchanged/)).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Comparison" }, { timeout: 3000 })).toBeInTheDocument();

    // Confirm them again: Run is available, the summary shows the new scaling.
    await user.click(screen.getByRole("button", { name: /Representation \(needs review\)/ }));
    await continueTo(user, "review");
    expect(screen.getByRole("button", { name: "Run 3 experiments" })).toBeEnabled();
    expect(screen.getByRole("region", { name: "Experiment summary" })).toHaveTextContent("Preprocessingrange");
  });

  it("shows each stage's input and expected output, labelled as not computed", async () => {
    const { user } = setup();
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Classical PCA/ }));
    expect(screen.getByText("expected · not computed yet")).toBeInTheDocument();
    expect(screen.getByTestId("expected-output")).toHaveTextContent("40 samples × 30 features → 2 retained components");
  });

  it("keeps finished results in the browser: readable and exportable with the server gone (#76)", async () => {
    const { user } = setup();
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 3 experiments" }));
    expect(await screen.findByText(/Saved in this browser; the server was told it may remove its copy/, {}, { timeout: 4000 })).toBeInTheDocument();
    cleanup();                                                                   // close the tab

    // Reopen with a server that answers nothing: history and results come from IndexedDB.
    const offline = new FixtureApiClient({ delayMs: 0 });
    const down = () => Promise.reject(new Error("Cannot reach the API"));
    for (const name of ["getComparison", "getRun", "exportFile", "getRunStatus", "getBundle", "listRuns"] as const) {
      vi.spyOn(offline, name).mockImplementation(down);
    }
    const again = userEvent.setup();
    render(<App api={offline} pollIntervalMs={5} />);
    await openHistory(again, "Experiments");
    const list = await screen.findByRole("list", { name: "Experiments" });
    expect(list).toHaveTextContent("demonstration");
    await again.click(within(list).getByRole("button", { name: /3 runs/ }));
    expect(await screen.findByRole("heading", { name: "Comparison" }, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByText(/Readable without the server/)).toBeInTheDocument();
    const qaoa = screen.getAllByRole("button").find((b) => b.closest("th")?.textContent?.startsWith("QAOA"))!;
    await again.click(qaoa);
    await again.click(await screen.findByRole("tab", { name: "Provenance" }));
    const exportButton = await screen.findByRole("button", { name: /record\.json/ });
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    await again.click(exportButton);
    await waitFor(() => expect(click).toHaveBeenCalled());                       // exported from the saved copy
    expect(offline.exportFile).not.toHaveBeenCalled();
  });

  it("after a run: charts compare the measures, clusters are named, and a new experiment is one click away", async () => {
    const { user } = setup();
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 3 experiments" }));
    const charts = await screen.findByRole("region", { name: "At a glance" }, { timeout: 3000 });
    for (const title of ["Silhouette", "ARI", "Time", "Shots"]) expect(within(charts).getByText(title)).toBeInTheDocument();
    expect(within(charts).getAllByRole("img", { name: /^Silhouette, (K-Means|Spectral|QAOA)/ })).toHaveLength(3);
    expect(within(charts).getByRole("img", { name: /^Shots, K-Means: 0$/ })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Comparison" })).toHaveTextContent(/Mostly (benign|malignant) \d+/);

    await user.click(screen.getByRole("button", { name: "Change settings and run again" }));
    expect(screen.getByRole("heading", { name: "Review & run" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Results \(/ }));
    await user.click(await screen.findByRole("button", { name: "Start a new experiment" }, { timeout: 3000 }));
    expect(screen.getByRole("heading", { name: "Data" })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "Experiment summary" })).toHaveTextContent("40 samples");   // defaults again
  });

  it("lists the clustering methods as bullets and leaves the raw request out of the review", async () => {
    const { user } = setup();
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    const expected = screen.getByTestId("expected-output");
    expect(expected).toHaveTextContent("3 runs on the same 12-sample subset (seed 42):");
    expect(within(expected).getAllByRole("listitem").map((li) => li.textContent)).toEqual(["K-Means", "Spectral", "QAOA (COBYLA)"]);
    const summary = screen.getByRole("region", { name: "Experiment summary" });
    await user.click(within(summary).getByRole("button", { name: /^Show/ }));
    expect(within(summary).getAllByRole("listitem").map((li) => li.textContent)).toEqual(["K-Means", "Spectral", "QAOA (COBYLA)"]);
    await continueTo(user, "review");
    expect(screen.queryByText("Request sent to the server")).not.toBeInTheDocument();
    expect(within(screen.getByRole("region", { name: "Configuration" })).getAllByRole("listitem").length).toBeGreaterThanOrEqual(4);
  });
});
