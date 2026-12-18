import { render, screen, within } from "@testing-library/react";
import { FixtureApiClient } from "../api/fixtureClient";
import type { RunEnvelope } from "../api/types";
import { ResultsScreen } from "./ResultsScreen";

// The saved paired noise study (#49): ideal and readout noise at the same frozen angles.
const IDEAL = "run-7938b845663244bea1e83ec8203d9299";
const READOUT = "run-ef5773d92b884ee882929aaa5ba6a66d";

async function showComparison(change?: (readout: RunEnvelope) => void) {
  const api = new FixtureApiClient({ delayMs: 0 });
  const getRun = api.getRun.bind(api);
  api.getRun = async (id: string) => {
    const run = structuredClone(await getRun(id));
    if (id === READOUT) change?.(run);
    return run;
  };
  render(<ResultsScreen api={api} runIds={[IDEAL, READOUT]} onBack={() => {}} onOpen={() => {}} />);
  await screen.findByRole("heading", { name: "Comparison" });
  return within(screen.getByRole("rowheader", { name: "Shift from ideal at the same angles" }).closest("tr")!);
}

describe("noise comparison (#26: never a shift between different angles)", () => {
  it("shows the shift for paired runs at the same frozen angles", async () => {
    const row = await showComparison();
    expect(row.getByText("+0.034")).toBeInTheDocument();
    expect(screen.getByText(/only the noise differs/)).toBeInTheDocument();
  });

  it("refuses a shift when a run trained its own angles (readout noise may be optimized since #55)", async () => {
    const row = await showComparison((run) => {
      run.record.configuration.parameters = { ...run.record.configuration.parameters!, mode: "optimized", fixed: null };
      run.record.outputs.qaoa!.parameters = [0.71, 1.12];
    });
    expect(row.getByText("not comparable: different angles")).toBeInTheDocument();
    expect(screen.queryByText(/only the noise differs/)).not.toBeInTheDocument();
    expect(screen.getByText(/Each run trained its own angles/)).toBeInTheDocument();
  });

  it("refuses a noise-only shift when the same angles were run on different graphs", async () => {
    const row = await showComparison((run) => {
      const graph = run.record.outputs.graph as { weights: number[][] };
      graph.weights[0][1] += 0.1;
      graph.weights[1][0] += 0.1;
    });
    expect(row.getByText("not comparable: different or missing graph data")).toBeInTheDocument();
    expect(screen.queryByText(/only the noise differs/)).not.toBeInTheDocument();
  });

  it("uses the same setup-inclusive runtime in the chart and table", async () => {
    await showComparison((run) => {
      Object.assign(run.record.timing, { end_to_end_seconds: 4, measured_pipeline_seconds: 1 });
    });
    expect(screen.getByRole("img", { name: /Time, QAOA.*Readout noise.*4\.00 s/ })).toBeInTheDocument();
    const row = screen.getByRole("rowheader", { name: "Time" }).closest("tr")!;
    expect(within(row).getByText("4.00 s")).toBeInTheDocument();
  });
});
