// Classical versus quantum-assisted PCA in one experiment (#78). Fixture mode replays REAL live comparison
// runs (scripts/export_pca_comparison_fixtures.py); the partial-failure view uses one of them with the
// quantum branch removed.
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { FixtureApiClient } from "../api/fixtureClient";
import capabilitiesJson from "../fixtures/capabilities.json";
import pairedJson from "../fixtures/pca_comparison_runs.json";
import type { Capabilities, RepresentationComparison, RunEnvelope } from "../api/types";
import { defaultForm, runCount, serializeForm, validateForm } from "../state/form";
import { ExperimentStore } from "../storage/experiments";
import { continueTo, toStage } from "../test/pipeline";
import { PairedComparison } from "./PairedComparison";

const capabilities = capabilitiesJson as Capabilities;
const features = Array.from({ length: 30 }, (_, i) => `f${i}`);
const paired = pairedJson as unknown as { runs: RunEnvelope[] };

function setup() {
  const api = new FixtureApiClient({ delayMs: 0 });
  const user = userEvent.setup();
  render(<App api={api} pollIntervalMs={5} />);
  return { api, user };
}

describe("classical versus quantum-assisted PCA (#78)", () => {
  it("is an explicit Representation option whose review shows both branches and the run count", async () => {
    const { user } = setup();
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Compare classical and quantum-assisted PCA/ }));
    expect(screen.getByTestId("expected-output")).toHaveTextContent("569 samples × 30 features → 2 classical components AND 2 measured components (simulated), same population");
    expect(screen.getByText(/Paired:/).closest("li")).toHaveTextContent("4 runs (at most 12)");
    expect(screen.getByRole("combobox", { name: "Retained dimensions" })).toHaveValue("2");
    await continueTo(user, "review");
    expect(screen.getByRole("heading", { name: "Runs to queue (4)" })).toBeInTheDocument();
    expect(screen.getByText("Classical PCA → K-Means")).toBeInTheDocument();
    expect(screen.getByText("Quantum-assisted PCA → Spectral")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Run 4 experiments" })).toBeEnabled();
  });

  it("refuses unsupported combinations before submission and serializes the comparison", () => {
    const form = { ...defaultForm(features), reduction: "compare_pca" as const, pcaComponents: 2, quantumSeed: 7 };
    expect(runCount(form)).toBe(4);
    expect(validateForm({ ...form, pcaComponents: 3 }, features, capabilities).pcaComponents).toMatch(/keeps 2 or 4 components/);
    expect(validateForm({ ...form, features: features.slice(0, 5) }, features, capabilities).reduction).toMatch(/all 30 features/);
    expect(validateForm({ ...form, scaling: "range" }, features, capabilities).reduction).toMatch(/z-score/);
    const many = { ...form, methods: { kmeans: true, spectral: true, qaoa: true },
                   qaoa: { ...form.qaoa, optimizers: ["cobyla", "spsa", "adam"] as ("cobyla" | "spsa" | "adam")[], conditions: { ...form.qaoa.conditions, readout: true } } };
    expect(validateForm(many, features, capabilities).compareRuns).toMatch(/at most 12 runs/);
    expect(serializeForm(form, features).preprocessing).toEqual({
      scaling: "zscore", pca_components: 2, pca_method: "compare", quantum_pca: { preset: "wdbc_full_feature_v1", seed: 7 } });
  });

  it("runs both branches and shows the representations first, then clustering grouped by method", async () => {
    const { user } = setup();
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Compare classical and quantum-assisted PCA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));
    // The runs table labels each run's representation.
    expect((await screen.findAllByText("quantum-assisted PCA", {}, { timeout: 3000 })).length).toBeGreaterThan(0);

    const fits = await screen.findByRole("region", { name: "Representation comparison" }, { timeout: 4000 });
    expect(fits).toHaveTextContent("Both fitted once on the same 569 samples × 30 features (z-score, labels not used), at 2 dimensions.");
    const variance = within(fits).getByRole("rowheader", { name: /Captured variance/ }).closest("tr")!;
    expect(variance.textContent).toMatch(/\d+\.\d%.*\d+\.\d%/);
    const discovery = within(fits).getByRole("rowheader", { name: "Discovery shots" }).closest("tr")!;
    expect(discovery).toHaveTextContent("0");
    expect(discovery).toHaveTextContent("1,048,576");                           // classical: none; measured: counted
    expect(within(fits).getByLabelText("Subspace agreement")).toHaveTextContent(/mean cos².*0\.99\d/);
    expect(fits).toHaveTextContent(/never compared one by one/);
    expect(fits).toHaveTextContent(/not a hardware speed-up/);

    const runs = screen.getByRole("region", { name: "Clustering on each representation" });
    const groups = within(runs).getAllByRole("rowheader").map((h) => h.textContent);
    expect(groups).toEqual(["K-Means", "Spectral"]);
    expect(within(runs).getAllByText("Classical PCA")).toHaveLength(2);
    expect(runs).not.toHaveTextContent(/Own cost/);                             // objective costs are not scores here
    // A run's details are one click away (after the save, so the table is not being swapped to the stored copy).
    await screen.findByText(/Saved in this browser/, {}, { timeout: 4000 });
    const table = screen.getByRole("region", { name: "Clustering on each representation" });
    await user.click(within(table).getAllByRole("button", { name: /K-Means on Quantum-assisted PCA/ })[0]);
    expect(await screen.findByRole("tab", { name: "Representation" })).toBeInTheDocument();
  });

  it("keeps both fits and the comparison when the experiment is saved in the browser", async () => {
    const { user } = setup();
    await toStage(user, "representation");
    await user.click(screen.getByRole("radio", { name: /Compare classical and quantum-assisted PCA/ }));
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 4 experiments" }));
    await screen.findByText(/Saved in this browser/, {}, { timeout: 4000 });
    const store = await ExperimentStore.open("fixture");
    const [entry] = await store.list();
    const bundle = (await store.bundle(entry.comparison_id))!;
    expect(Object.keys(bundle.fits)).toHaveLength(2);
    expect(bundle.representation_comparison?.available).toBe(true);
    expect(new Set(bundle.runs.map((r) => r.representation))).toEqual(new Set(["classical", "quantum"]));
    await waitFor(() => expect(bundle.runs.every((r) => r.envelope?.representation_comparison)).toBe(true));
    store.close();
  });

  it("shows a failed branch as missing, never as a substitute or a fabricated pair", () => {
    const classical = paired.runs.filter((r) => r.comparison_id?.endsWith("k2") && r.representation_fit?.branch === "classical");
    const real = classical[0].representation_comparison!;
    const failed: RepresentationComparison = {
      ...real, available: false, agreement: null, reason: "no agreement: the quantum fit did not complete",
      branches: { ...real.branches, quantum: { ...real.branches.quantum, status: "unresolved", reason: "unresolved reconstructed subspace boundary", captured_variance: null } },
    };
    render(<PairedComparison runs={classical} comparison={failed} onOpen={() => {}} />);
    expect(screen.getByText(/No agreement measured: no agreement: the quantum fit did not complete/)).toBeInTheDocument();
    expect(screen.getAllByText("no result: the quantum-assisted fit did not complete").length).toBe(3);
    expect(screen.getAllByText(/unresolved reconstructed subspace boundary/).length).toBeGreaterThan(0);
  });
});
