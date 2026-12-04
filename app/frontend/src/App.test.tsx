import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "./App";
import { FixtureApiClient } from "./api/fixtureClient";

function setup() {
  const api = new FixtureApiClient({ delayMs: 0 });
  const user = userEvent.setup();
  render(<App api={api} pollIntervalMs={5} />);
  return { api, user };
}

async function toExperiment(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole("button", { name: "Continue to features" }));
  await user.click(screen.getByRole("button", { name: "Continue to experiment" }));
}

describe("App in fixture mode", () => {
  it("labels fixture mode and simulation", async () => {
    setup();
    expect(screen.getByRole("note")).toHaveTextContent("Fixture mode: nothing is executed.");
    expect(await screen.findByText("Simulation only")).toBeInTheDocument();
  });

  it("shows validation, offers CSV upload only as planned, and blocks a failing dataset", async () => {
    const { user } = setup();
    expect(await screen.findByText(/Validation passed/)).toBeInTheDocument();
    expect(screen.getByText(/evaluation only, never a feature/)).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Upload CSV/ })).toBeDisabled();
    await user.click(screen.getByRole("radio", { name: /missing value/ }));
    expect(await screen.findByText(/Validation failed/)).toBeInTheDocument();
    expect(screen.getByText(/Row 17/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue to features" })).toBeDisabled();
  });

  it("never offers the diagnosis as a feature, and offers quantum-assisted PCA as the server supports it (#71)", async () => {
    const { user } = setup();
    await user.click(await screen.findByRole("button", { name: "Continue to features" }));
    expect(screen.getByRole("heading", { name: "Features (30 of 30 selected)" })).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /diagnosis/i })).not.toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Quantum-assisted PCA/ })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.getByText("Select at least one feature.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue to experiment" })).toBeDisabled();
  });

  it("names the noise limit beside Run and offers the Noise study preset", async () => {
    const { user } = setup();
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));          // 12 samples
    await user.click(screen.getByRole("checkbox", { name: /Gate noise/ }));
    await user.click(screen.getByRole("radio", { name: "Frozen angles" }));
    expect(document.getElementById("run-blocked")).toHaveTextContent("Gate noise supports up to 8 samples (density-matrix simulation). You selected 12.");
    await user.click(screen.getByRole("button", { name: /Use the Noise study preset/ }));
    expect((screen.getByRole("spinbutton", { name: "Samples" }) as HTMLInputElement).value).toBe("8");
    expect(document.getElementById("run-blocked")).toBeNull();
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
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));
    expect(submit.mock.calls[0][0].methods[0].parameters![0]).toBe(0.6175685558025638);
  });

  it("blocks QAOA over the qubit limit before anything is sent", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("checkbox", { name: /QAOA/ }));
    const run = screen.getByRole("button", { name: "Run 3 experiments" });
    expect(run).toBeDisabled();
    // The exact reason sits beside the disabled button (and under the field).
    const reasons = document.getElementById(run.getAttribute("aria-describedby")!)!;
    expect(reasons).toHaveTextContent("Run is disabled:QAOA supports up to 20 samples (one qubit per sample). You selected 40.");
    await user.clear(screen.getByRole("spinbutton", { name: "Samples" }));
    await user.type(screen.getByRole("spinbutton", { name: "Samples" }), "12");
    expect(run).toBeEnabled();
    expect(submit).not.toHaveBeenCalled();
  });

  it("runs the small QAOA preset end to end, submitting once, and shows honest results", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Small QAOA/ }));
    const run = screen.getByRole("button", { name: "Run 3 experiments" });
    await user.dblClick(run);

    expect(await screen.findByRole("heading", { name: /Comparison cmp-fixture-/ })).toBeInTheDocument();
    expect(submit).toHaveBeenCalledTimes(1);
    const body = submit.mock.calls[0][0];
    expect(body.subset).toEqual({ n_samples: 12, seed: 42 });
    expect(body.methods.map((m) => m.method)).toEqual(["kmeans", "spectral", "qaoa"]);
    expect(submit.mock.calls[0][1]).toMatch(/.+/);

    await user.click(await screen.findByRole("button", { name: "Compare these 3 runs" }, { timeout: 2000 }));
    const comparison = await screen.findByRole("heading", { name: "Comparison" });
    expect(comparison).toBeInTheDocument();
    expect(screen.getByText(/never averaged or combined/)).toBeInTheDocument();

    const qaoaLink = screen.getAllByRole("button").find((b) => b.closest("th")?.textContent?.startsWith("QAOA"))!;
    await user.click(qaoaLink);
    expect(await screen.findByText(/Ideal simulation/)).toBeInTheDocument();
    expect(screen.getByText(/hardware: no/)).toBeInTheDocument();
    expect(screen.getByText(/estimates the expectation; not the answer’s cost/)).toBeInTheDocument();
    expect(screen.getByText(/Not the clustering representation/)).toBeInTheDocument();
    expect(screen.getByText(/labels used for selection: false/)).toBeInTheDocument();
  });

  it("runs the paired noise study at frozen angles and shows each condition's shift from ideal (#49)", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("button", { name: /Noise study/ }));
    // Noise needs frozen angles: copy them from the latest optimized ideal QAOA run.
    await user.click(screen.getByRole("button", { name: /Use angles from the latest optimized QAOA run/ }));
    expect(await screen.findByText(/Copied 2 angles from/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));

    const body = submit.mock.calls[0][0];
    expect(body.subset.n_samples).toBe(8);
    expect(body.methods.map((m) => m.noise)).toEqual([null, { gate: true, readout: false }, { gate: false, readout: true }, { gate: true, readout: true }]);
    expect(new Set(body.methods.map((m) => m.parameter_source_run_id)).size).toBe(1);

    await user.click(await screen.findByRole("button", { name: "Compare these 4 runs" }, { timeout: 2000 }));
    expect(await screen.findByText("Shift from ideal at the same angles")).toBeInTheDocument();
    expect(screen.getByText(/only the noise differs/)).toBeInTheDocument();

    const gateLink = screen.getAllByRole("button").find((b) => b.closest("th")?.textContent?.includes("Gate noise"))!;
    await user.click(gateLink);
    expect(await screen.findByText(/Noisy simulation, gate noise/)).toBeInTheDocument();
    expect(screen.getByText("Exact expected cost under the configured noise")).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Noise" })).toBeInTheDocument();
    expect(screen.getByText(/after each one-qubit gate/)).toBeInTheDocument();
  });

  it("draws the simulated circuit of a QAOA run, and settings change how numbers are shown", async () => {
    const { user } = setup();
    await user.click(await screen.findByRole("button", { name: /^Runs$/ }));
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
    await user.click(screen.getByRole("button", { name: /^Runs$/ }));
    const again = await screen.findByRole("region", { name: "Saved runs" });
    await waitFor(() => expect(within(again).getAllByRole("row").length).toBeGreaterThan(5));
    expect(within(again).getAllByRole("row").find((r) => r.textContent?.startsWith("QAOA"))!.textContent).toMatch(/\d\.\d{2}(?!\d)/);
    document.documentElement.classList.remove("dark");
    localStorage.clear();
  });

  it("lists saved runs including failed and invalid ones, with unavailable metrics explained", async () => {
    const { user } = setup();
    await user.click(await screen.findByRole("button", { name: /^Runs$/ }));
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
});
