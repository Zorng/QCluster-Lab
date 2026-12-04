// Regression tests for the break-ui pass: the worst-case data sets go through the same fixture
// API boundary as the demo data (src/fixtures/scenarios.ts).
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { App } from "./App";
import { openHistory } from "./test/pipeline";
import { FixtureApiClient } from "./api/fixtureClient";
import { formatSeconds } from "./state/format";

function app(scenario: "worst" | "empty" | "huge" | "one") {
  render(<App api={new FixtureApiClient({ delayMs: 0, scenario })} pollIntervalMs={5} />);
  return userEvent.setup();
}

describe("break-ui worst cases", () => {
  it("rolls long durations up into hours and minutes", () => {
    expect(formatSeconds(5432.1)).toBe("1 h 30 min 32 s");
    expect(formatSeconds(75)).toBe("1 min 15 s");
    expect(formatSeconds(2.3)).toBe("2.30 s");
    expect(formatSeconds(0.0004)).toBe("0.4 ms");
  });

  it("shows ten of 300 validation problems, with the rest behind a disclosure", async () => {
    const user = app("worst");
    await user.click(await screen.findByRole("radio", { name: /missing value/ }));
    expect(await screen.findByText("300 problems:")).toBeInTheDocument();
    expect(screen.getAllByText(/Missing values are rejected/)).toHaveLength(10 + 290);   // 290 inside the closed <details>
    expect(screen.getByText("Show the other 290 problems")).toBeInTheDocument();
  });

  it("pages 1,000 saved runs 50 at a time", async () => {
    const user = app("huge");
    await openHistory(user, "All saved runs");
    expect(await screen.findByText("Showing 50 of 1,000 runs, newest first.")).toBeInTheDocument();
    const saved = screen.getByRole("region", { name: "Saved runs" });
    expect(within(saved).getAllByRole("row")).toHaveLength(51);
    await user.click(screen.getByRole("button", { name: "Show 50 more" }));
    expect(within(saved).getAllByRole("row")).toHaveLength(101);
  });

  it("offers a way forward when there are no runs", async () => {
    const user = app("empty");
    await screen.findByText(/Validation passed/);
    await openHistory(user, "All saved runs");
    await user.click(await screen.findByRole("button", { name: "Set up an experiment" }));
    expect(screen.getByRole("heading", { name: "Data" })).toBeInTheDocument();             // the pipeline's first stage
  });

  it("labels execution from the record, shows a long failure once, and formats big counts", async () => {
    const user = app("worst");
    await openHistory(user, "All saved runs");
    const saved = await screen.findByRole("region", { name: "Saved runs" });
    await waitFor(() => expect(within(saved).getAllByRole("row").length).toBeGreaterThan(5));

    const open = async (idPart: string) => {
      // Look the list up again each time: going back renders a new one.
      const list = await screen.findByRole("region", { name: "Saved runs" });
      await waitFor(() => expect(within(list).getAllByRole("row").length).toBeGreaterThan(5));
      const row = within(list).getAllByRole("row").find((r) => r.innerHTML.includes(idPart))!;
      await user.click(within(row).getByRole("button", { name: /^View/ }));
    };
    await open("futuremethod");
    expect(await screen.findByText("Classical computation · no quantum resources")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Back to all runs" }));
    await open("longerror000");
    expect(await screen.findAllByText(/MemoryError/)).toHaveLength(1);

    await user.click(screen.getByRole("button", { name: "Back to all runs" }));
    await open("deepqaoa0p10");
    expect(await screen.findByText(/1 of 1,000,000 shots/)).toBeInTheDocument();
    expect(screen.getByText(/1 h 30 min 32 s from preprocessing to partition/)).toBeInTheDocument();
    expect(screen.getByText(/10 layers/)).toBeInTheDocument();
  });
});
