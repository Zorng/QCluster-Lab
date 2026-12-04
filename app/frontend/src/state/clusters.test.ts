import type { RunRecord } from "../api/types";
import { clusterLabel, clusterNames } from "./clusters";

function record(labels: number[], diagnosis: string[] | null): RunRecord {
  const ids = labels.map((_, i) => `s${i}`);
  return { outputs: { solver: { sample_ids: ids, labels },
    evaluation: { reference_labels: diagnosis ? { sample_ids: ids, diagnosis } : null } } } as unknown as RunRecord;
}

describe("naming clusters by their majority diagnosis (after clustering)", () => {
  it("names each cluster by its majority, with the count", () => {
    const names = clusterNames(record([0, 0, 0, 1, 1, 1], ["B", "B", "M", "M", "M", "M"]));
    expect(names.get(0)).toEqual({ name: "Mostly benign", detail: "2 of 3 benign" });
    expect(names.get(1)).toEqual({ name: "Mostly malignant", detail: "3 of 3 malignant" });
    expect(clusterLabel(names, "1")).toBe("Mostly malignant");
  });

  it("calls a tie mixed, and keeps both counts", () => {
    expect(clusterNames(record([0, 0, 1, 1], ["B", "M", "B", "B"])).get(0)).toEqual({ name: "Mixed", detail: "1 benign · 1 malignant" });
  });

  it("falls back to the cluster number without reference labels", () => {
    const names = clusterNames(record([0, 1], null));
    expect(clusterLabel(names, 0)).toBe("Cluster 0");
    expect(clusterLabel(new Map(), 3)).toBe("Cluster 3");
    expect(clusterLabel(names, null)).toBe("no cluster");
  });
});
