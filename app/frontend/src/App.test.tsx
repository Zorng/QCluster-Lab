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

  it("never offers the diagnosis as a feature and keeps quantum PCA disabled", async () => {
    const { user } = setup();
    await user.click(await screen.findByRole("button", { name: "Continue to features" }));
    expect(screen.getByRole("heading", { name: "Features (30 of 30 selected)" })).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: /diagnosis/i })).not.toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Quantum PCA/ })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.getByText("Select at least one feature.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue to experiment" })).toBeDisabled();
  });

  it("blocks QAOA over the qubit limit before anything is sent", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await toExperiment(user);
    await user.click(screen.getByRole("checkbox", { name: /QAOA/ }));
    expect(screen.getByText(/QAOA needs at most 20 samples \(one qubit per sample\)\. Current: 40/)).toBeInTheDocument();
    const run = screen.getByRole("button", { name: "Run 3 experiments" });
    expect(run).toBeDisabled();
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

  it("lists saved runs including failed and invalid ones, with unavailable metrics explained", async () => {
    const { user } = setup();
    await user.click(await screen.findByRole("button", { name: "④ Runs" }));
    const saved = await screen.findByRole("region", { name: "Saved runs" });
    await waitFor(() => expect(within(saved).getAllByRole("row").length).toBeGreaterThan(8));
    expect(within(saved).getByText(/✕/).closest("tr")).toHaveTextContent("failed");
    expect(within(saved).getByText(/completed but invalid/)).toBeInTheDocument();

    const failedRow = within(saved).getByText(/✕/).closest("tr")!;
    await user.click(within(failedRow).getByRole("button", { name: /^View/ }));
    expect(await screen.findByText(/Failure: fixture_solver_failure/)).toBeInTheDocument();
    expect(screen.getByText(/No clusters: the run returned no partition/)).toBeInTheDocument();
    expect(screen.getAllByText(/not configured/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Synthetic fixture run/)).toBeInTheDocument();
  });
});
