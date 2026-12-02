import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FixtureApiClient } from "../api/fixtureClient";
import { ApiError, type Comparison } from "../api/types";
import { RunsScreen } from "./RunsScreen";

function stubComparison(runs: Comparison["runs"]) {
  const api = new FixtureApiClient({ delayMs: 0 });
  const getComparison = vi.spyOn(api, "getComparison").mockResolvedValue({ comparison_id: "cmp-x", runs });
  return { api, getComparison };
}

const status = (run_id: string, state: Comparison["runs"][number]["state"]) => ({
  run_id, comparison_id: "cmp-x", method: "kmeans", state, stage: null,
  submitted_at: null, started_at: null, finished_at: null,
});

describe("RunsScreen", () => {
  it("leaves lost runs out of the comparison and says so", async () => {
    const { api } = stubComparison([status("a", "completed"), status("b", "completed"), status("c", "lost")]);
    const onOpen = vi.fn();
    render(<RunsScreen api={api} comparisonId="cmp-x" pollIntervalMs={5} onOpen={onOpen} />);
    await userEvent.click(await screen.findByRole("button", { name: "Compare these 2 runs" }));
    expect(onOpen).toHaveBeenCalledWith(["a", "b"]);
    expect(screen.getByText(/Lost runs, and runs that stopped before saving a record, are left out/)).toBeInTheDocument();
  });

  it("stops polling after a permanent error such as an unknown comparison", async () => {
    const api = new FixtureApiClient({ delayMs: 0 });
    const getComparison = vi.spyOn(api, "getComparison")
      .mockRejectedValue(new ApiError(404, { code: "run_not_found", message: "No comparison cmp-x." }));
    render(<RunsScreen api={api} comparisonId="cmp-x" pollIntervalMs={5} onOpen={vi.fn()} />);
    expect(await screen.findByText(/Stopped checking/)).toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(getComparison).toHaveBeenCalledTimes(1);
  });
});
