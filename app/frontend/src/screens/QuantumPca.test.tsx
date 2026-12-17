// Quantum-assisted PCA in the application (#72), against the agreed #71 contract. Fixture mode replays a
// real live run (scripts/export_quantum_pca_fixtures.py); pending and failed states use stubbed statuses.
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { FixtureApiClient } from "../api/fixtureClient";
import capabilitiesJson from "../fixtures/capabilities.json";
import { ApiError, type Capabilities, type Comparison } from "../api/types";
import { defaultForm, serializeForm, validateForm } from "../state/form";
import { RunsScreen } from "./RunsScreen";
import { RepresentationStage } from "./stages";
import { continueTo, toStage } from "../test/pipeline";

const capabilities = capabilitiesJson as Capabilities;
const features = Array.from({ length: 30 }, (_, i) => `f${i}`);

function setup(api = new FixtureApiClient({ delayMs: 0 })) {
  const user = userEvent.setup();
  render(<App api={api} pollIntervalMs={5} />);
  return { api, user };
}

/** The Representation stage, where the reduction is chosen (waits for validation: no cold-start race). */
const toFeatures = (user: ReturnType<typeof userEvent.setup>) => toStage(user, "representation");

async function chooseQuantumPca(user: ReturnType<typeof userEvent.setup>) {
  await toFeatures(user);
  await user.click(screen.getByRole("radio", { name: /Quantum-assisted PCA/ }));
}

describe("quantum-assisted PCA (#72)", () => {
  it("is selectable when the server supports it, and explains fitting vs clustered samples", async () => {
    const { user } = setup();
    await chooseQuantumPca(user);
    expect(screen.getByRole("radio", { name: /Quantum-assisted PCA/ })).toBeChecked();
    expect(screen.getByText(/Fitted on the full dataset:/)).toBeInTheDocument();
    expect(screen.getByText(/Clustered on your subset:/)).toBeInTheDocument();
    expect(screen.getByText(/1,048,576 discovery shots/)).toBeInTheDocument();
    expect(screen.getByText(/never falls back to classical PCA/)).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Retained dimensions" })).toHaveValue("2");
    // Expected output, before anything runs: fitted on every row, the clustered subset's rows used.
    expect(screen.getByTestId("expected-output")).toHaveTextContent("569 samples × 30 features → 2 measured components (simulated)");
  });

  it("is shown as unavailable when the server does not support it", async () => {
    const api = new FixtureApiClient({ delayMs: 0 });
    vi.spyOn(api, "getCapabilities").mockResolvedValue({
      ...capabilities,
      options: capabilities.options.map((o) => (o.id === "quantum_pca" ? { area: o.area, id: o.id, status: "planned", reason: "Not configured on this server" } : o)),
    });
    const { user } = setup(api);
    await toFeatures(user);
    expect(screen.getByRole("radio", { name: /Quantum-assisted PCA/ })).toBeDisabled();
    expect(screen.getByText("Not configured on this server")).toBeInTheDocument();
  });

  it("explains unsupported combinations before submission and serializes the preset", () => {
    const form = { ...defaultForm(features), reduction: "quantum_pca" as const, pcaComponents: 2, quantumSeed: 7 };
    expect(validateForm({ ...form, pcaComponents: 3 }, features, capabilities).pcaComponents)
      .toBe("Quantum-assisted PCA keeps 2 or 4 components. You selected 3.");
    expect(validateForm({ ...form, features: features.slice(0, 5) }, features, capabilities).reduction)
      .toBe("Quantum-assisted PCA is fitted on all 30 features. You selected 5.");
    expect(validateForm({ ...form, scaling: "range" }, features, capabilities).reduction)
      .toBe("Quantum-assisted PCA uses z-score scaling. You selected range.");
    expect(validateForm({ ...form, nSamples: 3, pcaComponents: 4 }, features, capabilities).pcaComponents).toBeUndefined(); // k ≤ n−1 does not apply
    expect(serializeForm(form, features).preprocessing).toEqual({
      scaling: "zscore", pca_components: 2, pca_method: "quantum", quantum_pca: { preset: "wdbc_full_feature_v1", seed: 7 },
    });
  });

  it("previews the planned selected-feature budget and uses the new preset only on supported servers", async () => {
    const api = new FixtureApiClient({ delayMs: 0 });
    const validation = await api.validateDataset("wdbc");
    const names = validation.features.map((feature) => feature.name);
    const historical = capabilities.options.find((option) => option.id === "quantum_pca")!;
    const live: Capabilities = { ...capabilities, options: [...capabilities.options, {
      ...historical, id: "quantum_pca_selected", preset: { ...historical.preset!, preset: "wdbc_selected_features_v1",
        components: [1, 2, 3, 4], tomography_settings: null, fit_population: "all_rows_selected_features" },
    }] };
    const form = { ...defaultForm(names), features: names.slice(0, 2), reduction: "compare_pca" as const, pcaComponents: 1 };
    expect(validateForm(form, names, live)).toEqual({});
    expect(validateForm(form, names, live, "diagnosis", [names[1]]).reduction).toMatch(/2 nonconstant features/);
    expect(serializeForm(form, names, live).preprocessing.quantum_pca?.preset).toBe("wdbc_selected_features_v1");
    expect(serializeForm({ ...form, features: names, pcaComponents: 2 }, names, live).preprocessing.quantum_pca?.preset)
      .toBe("wdbc_full_feature_v1");
    render(<RepresentationStage form={form} validation={validation} capabilities={live} errors={{}} onChange={() => {}} />);
    expect(screen.getByRole("combobox", { name: "Retained dimensions" })).toHaveValue("1");
    expect(screen.getByText(/8,192 shots × 3 tomography settings/)).toBeInTheDocument();
    expect(screen.getByText("Silhouette uses all 30 scaled original features.")).toBeInTheDocument();
  });

  it("runs once, shows the representation fit with its own cost, and exports the fit", async () => {
    const { api, user } = setup();
    const submit = vi.spyOn(api, "submitRuns");
    await chooseQuantumPca(user);
    await continueTo(user, "clustering");
    expect(screen.getByText(/2 dimensions fitted on the/)).toBeInTheDocument();
    await continueTo(user, "review");
    await user.dblClick(screen.getByRole("button", { name: "Run 2 experiments" }));
    expect(submit).toHaveBeenCalledTimes(1);                                    // no accidental duplicate
    await screen.findByRole("heading", { name: "Comparison" }, { timeout: 3000 });
    await user.click(screen.getAllByRole("button").find((b) => b.closest("th")?.textContent?.startsWith("K-Means"))!);
    expect(await screen.findByRole("heading", { name: /, using quantum-assisted PCA coordinates \(k = 2, fitted on 569 samples\)/ })).toBeInTheDocument();
    const fit = screen.getByRole("region", { name: "Representation fit" });
    expect(fit).toHaveTextContent("569 samples × 30 features");
    expect(within(fit).getByRole("rowheader", { name: "Discovery shots" }).closest("tr")).toHaveTextContent("1,048,576");
    expect(within(fit).getByRole("rowheader", { name: /rejected \(still counted\)/ }).closest("tr")).toHaveTextContent("1,875,052");
    const blob = await api.exportFile((await api.listRuns()).find((r) => r.run_id)!.run_id, "record.json");
    expect(blob.size).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: /representation_fit\.json/ })).toBeInTheDocument();
  });

  it("keeps a server validation error visible and leaves the form for correction", async () => {
    const { api, user } = setup();
    vi.spyOn(api, "submitRuns").mockRejectedValue(new ApiError(422, {
      code: "limit_exceeded", message: "Quantum-assisted PCA keeps 2 or 4 components. You selected 3.",
      field: "preprocessing.pca_components",
    }));
    await chooseQuantumPca(user);
    await continueTo(user, "review");
    await user.click(screen.getByRole("button", { name: "Run 2 experiments" }));
    const alert = await screen.findByText(/Submission failed:/);
    expect(alert).toHaveTextContent("Quantum-assisted PCA keeps 2 or 4 components. You selected 3. (preprocessing.pca_components) [422 limit_exceeded]");
    expect(screen.getByRole("heading", { name: "Review & run" })).toBeInTheDocument();  // still on the review, nothing queued
    expect(screen.getByRole("button", { name: "Run 2 experiments" })).toBeEnabled();
  });

  it("shows the real representation_fit stage while pending, and a failed reconstruction without a classical substitute", async () => {
    const api = new FixtureApiClient({ delayMs: 0 });
    const base = { comparison_id: "cmp-q", method: "kmeans", submitted_at: null, started_at: null, finished_at: null };
    const pending: Comparison["runs"] = [{ ...base, run_id: "run-a", state: "running", stage: "representation_fit" },
                                         { ...base, run_id: "run-b", state: "queued", stage: null }];
    const failed: Comparison["runs"] = pending.map((r) => ({ ...r, state: "failed", stage: null,
      error: "RuntimeError: quantum-assisted PCA unresolved: insufficient resolved phase peaks including boundary (fit pca-1; no classical fallback)" }));
    // Pending until the test has seen the stage, then failed: no race with the 5 ms polling.
    let phase: "pending" | "failed" = "pending";
    const getComparison = vi.spyOn(api, "getComparison")
      .mockImplementation(async () => ({ comparison_id: "cmp-q", runs: phase === "pending" ? pending : failed }));
    render(<RunsScreen api={api} comparisonId="cmp-q" pollIntervalMs={5} onOpen={() => {}} />);
    expect(await screen.findByText("representation fit")).toBeInTheDocument();
    phase = "failed";
    const errors = await screen.findAllByText(/quantum-assisted PCA unresolved.*no classical fallback/);
    expect(errors).toHaveLength(2);
    for (const button of screen.getAllByRole("button", { name: /^View/ }).slice(0, 2)) expect(button).toBeDisabled();
    expect(screen.queryByRole("button", { name: /^Compare these/ })).not.toBeInTheDocument();
    expect(getComparison).toHaveBeenCalled();
  });
});
