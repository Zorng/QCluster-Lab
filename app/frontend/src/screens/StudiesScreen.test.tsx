import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "../App";
import { FixtureApiClient } from "../api/fixtureClient";
import type { Scenario } from "../api/fixtureClient";

// Fixture mode serves the backend reader's output over trimmed REAL exports (#65).
async function openStudies(scenario: Scenario = "demo") {
  const user = userEvent.setup();
  render(<App api={new FixtureApiClient({ delayMs: 0, scenario })} pollIntervalMs={5} />);
  await user.click(await screen.findByRole("button", { name: "Saved studies" }));
  await screen.findByRole("heading", { name: "Saved studies" });
  return user;
}

const region = (title: RegExp) => screen.getByRole("region", { name: title });

describe("Saved studies (#65)", () => {
  it("lists every kind with its notebook and folder, labelling the earlier two-feature study", async () => {
    await openStudies();
    expect(await screen.findByRole("region", { name: /Full-feature PCA through clustering/ })).toHaveTextContent("results/full_feature_pca_clustering/study-*/");
    expect(region(/Two-feature PCA demonstration \(earlier study\)/)).toHaveTextContent("05_pca_comparison.ipynb");
    const zne = region(/zero-noise extrapolation/);
    expect(within(zne).getByText("partial")).toBeInTheDocument();
    expect(within(zne).getByText(/wdbc: skipped/)).toBeInTheDocument();
  });

  it("shows the #61 comparison with costs kept separate and the run records to download", async () => {
    const user = await openStudies();
    await user.click(within(region(/Full-feature PCA through clustering/)).getByRole("button", { name: /^View/ }));
    expect(await screen.findByRole("heading", { name: /144 valid, 0 invalid, 0 failed and 0 skipped/ })).toBeInTheDocument();
    const k2 = screen.getByRole("region", { name: "Downstream clustering at k = 2" });
    expect(within(k2).getAllByRole("row")).toHaveLength(4);                   // header + K-Means, spectral, QAOA
    expect(screen.getByRole("region", { name: "Costs, kept separate" })).toHaveTextContent("PCA measurement shots");
    expect(screen.getByText(/None: every planned attempt produced a valid partition/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Show 8 run files/ }));
    expect(screen.getAllByRole("button", { name: /runs\/run-.*\/record\.json/ }).length).toBe(2);
    expect(screen.getByRole("region", { name: "Provenance and downloads" })).toHaveTextContent("fa1aaca");
  });

  it("shows ZNE as cost estimates against the exact value, with the source run and the skipped replay", async () => {
    const user = await openStudies();
    const zne = region(/zero-noise extrapolation/);
    const completedRow = within(zne).getAllByRole("row").find((r) => r.textContent?.includes("completed"))!;
    await user.click(within(completedRow).getByRole("button", { name: /^View/ }));
    const wdbc = await screen.findByRole("region", { name: "Eight-sample WDBC replay" });
    expect(within(wdbc).getByText("run-af9ca030b64d4b6780cb5c62d630afa9")).toBeInTheDocument();
    expect(within(wdbc).getByRole("rowheader", { name: "ZNE" }).closest("tr")).toHaveTextContent("0.05320");
    expect(screen.getByText(/not cluster assignments/)).toBeInTheDocument();
  });

  it("shows the measured PCA subspaces at both dimensions without calling them ordered axes", async () => {
    const user = await openStudies();
    await user.click(within(region(/Full-feature PCA subspaces/)).getByRole("button", { name: /^View/ }));
    expect(await screen.findByRole("heading", { name: /6 of 6 measured PCA fits completed at k = 2 and 4/ })).toBeInTheDocument();
    expect(screen.getByRole("region", { name: "k = 4 retained components" })).toHaveTextContent("0.7924");
    expect(screen.getByText(/not a set of ordered classical axes/)).toBeInTheDocument();
  });

  it("compares QAOA + COBYLA, SPSA and Adam side by side from Notebook 16", async () => {
    const user = await openStudies();
    await user.click(within(region(/QAOA optimizers compared/)).getByRole("button", { name: /^View/ }));
    expect(await screen.findByRole("heading", { name: /COBYLA, SPSA and Adam on matched QAOA runs: 24 of 24 attempts valid/ })).toBeInTheDocument();
    const finite = screen.getByRole("region", { name: /Finite-shot training/ });
    expect(within(finite).getAllByRole("rowheader").map((h) => h.textContent)).toEqual(["QAOA + COBYLA", "QAOA + SPSA", "QAOA + Adam"]);
    expect(within(finite).getByRole("rowheader", { name: "QAOA + SPSA" }).closest("tr")).toHaveTextContent("102,400");
    for (const header of ["Silhouette", "ARI", "Optimizer time", "Circuit executions", "Shots"]) {
      expect(within(finite).getByRole("columnheader", { name: header })).toBeInTheDocument();
    }
  });

  it("makes failed, missing and malformed studies explicit (worst-case data)", async () => {
    const user = await openStudies("worst");
    const clustering = region(/Full-feature PCA through clustering/);
    expect(within(clustering).getByText("incomplete")).toBeInTheDocument();
    expect(within(clustering).getByText("study.json is missing")).toBeInTheDocument();
    expect(within(clustering).getByText("malformed")).toBeInTheDocument();
    const malformed = within(clustering).getAllByRole("row").find((r) => r.textContent?.includes("malformed"))!;
    await user.click(within(malformed).getByRole("button", { name: /^View/ }));
    expect(await screen.findByRole("heading", { name: "No results to show" })).toBeInTheDocument();
    expect(screen.getByText(/not valid JSON/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Back to saved studies" }));
    const pca = await screen.findByRole("region", { name: /Full-feature PCA subspaces/ });
    const failed = within(pca).getAllByRole("row").find((r) => r.textContent?.includes("derived-failed-fit"))!;
    await user.click(within(failed).getByRole("button", { name: /^View/ }));
    expect((await screen.findAllByText(/derived fixture: phase peaks unresolved/)).length).toBeGreaterThan(0);
    expect(screen.getByRole("heading", { name: /5 of 6 measured PCA fits completed/ })).toBeInTheDocument();
  });

  it("says where to put study folders when there are none", async () => {
    await openStudies("empty");
    expect((await screen.findAllByText(/No saved study\. Run/)).length).toBe(5);
  });

  it("marks quantum PCA as a saved study, not a runnable step", async () => {
    const user = userEvent.setup();
    render(<App api={new FixtureApiClient({ delayMs: 0 })} pollIntervalMs={5} />);
    await user.click(await screen.findByRole("button", { name: "Continue to features" }));
    expect(screen.getByRole("radio", { name: /Quantum PCA/ })).toBeDisabled();
    expect(screen.getByText("saved study only")).toBeInTheDocument();
    expect(screen.getByText(/the API does not run quantum PCA/)).toBeInTheDocument();
  });
});
