import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { CounterValue, MetricValue, StatusBadge } from "./common";
import { ProjectionPlot } from "./ProjectionPlot";

describe("MetricValue", () => {
  it("shows the reason for an unavailable metric instead of a number", () => {
    render(<MetricValue metric={{ value: null, reason: "single_class_reference_not_scored" }} />);
    expect(screen.getByText(/unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/single class reference not scored/)).toBeInTheDocument();
    expect(screen.queryByText("0.000")).not.toBeInTheDocument();
  });

  it("shows zero as a real score", () => {
    render(<MetricValue metric={{ value: 0, reason: null }} />);
    expect(screen.getByText("0.000")).toBeInTheDocument();
    expect(screen.queryByText(/unavailable/)).not.toBeInTheDocument();
  });
});

describe("CounterValue", () => {
  it("shows unknown for a null counter and 0 for a measured zero", () => {
    const { rerender } = render(<CounterValue value={null} />);
    expect(screen.getByText("unknown")).toBeInTheDocument();
    rerender(<CounterValue value={0} />);
    expect(screen.getByText("0")).toBeInTheDocument();
  });
});

describe("StatusBadge", () => {
  it.each([
    ["completed", true, "completed"],
    ["completed", false, "completed but invalid"],
    ["failed", null, "failed"],
    ["lost", null, "lost: the server stopped and no record was saved"],
    ["queued", null, "queued"],
  ] as const)("states %s (valid=%s) in words", (state, valid, text) => {
    render(<StatusBadge state={state} valid={valid} />);
    expect(screen.getByText(text, { exact: false })).toBeInTheDocument();
  });
});


describe("ProjectionPlot", () => {
  const projection = {
    available: true, label: "Display projection: test. Not the clustering representation.",
    sample_ids: ["a", "b"], coordinates: [[0, 0], [1, 1]] as [number, number][],
  };

  it("shows the same tooltip on hover and keyboard focus, cluster first", async () => {
    const user = userEvent.setup();
    render(<ProjectionPlot projection={projection} sampleIds={["a", "b"]} labels={[0, 1]} references={{ a: "B", b: "M" }} />);
    await user.hover(screen.getByRole("img", { name: /Sample b, cluster 1/ }));
    expect(screen.getByRole("tooltip")).toHaveTextContent("Cluster 1Sample b");
    await user.unhover(screen.getByRole("img", { name: /Sample b/ }));
    await user.tab();
    expect(screen.getByRole("tooltip")).toHaveTextContent("Cluster 0Sample a");
    expect(screen.getByRole("tooltip")).not.toHaveTextContent("Reference");
  });

  it("shows reference diagnoses only when asked, and offers a table view", async () => {
    const user = userEvent.setup();
    render(<ProjectionPlot projection={projection} sampleIds={["a", "b"]} labels={[0, 1]} references={{ a: "B", b: "M" }} />);
    await user.click(screen.getByRole("checkbox", { name: /reference diagnoses/ }));
    expect(screen.getByRole("img", { name: "Sample a, cluster 0, reference B" })).toBeInTheDocument();
    expect(screen.getByText("Coordinates as a table")).toBeInTheDocument();
  });

  it("explains a missing projection instead of drawing nothing", () => {
    render(<ProjectionPlot projection={{ available: false, reason: "no shared evaluation space in this record" }}
      sampleIds={[]} labels={null} references={null} />);
    expect(screen.getByText(/No display projection: no shared evaluation space/)).toBeInTheDocument();
  });
});
