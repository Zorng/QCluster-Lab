// @vitest-environment node
import runsJson from "../fixtures/runs.json";
import reference from "./circuit_reference.json";
import type { RunEnvelope } from "../api/types";
import { circuitFromRecord, executedOperations, layoutColumns, sectionOf } from "./circuit";

const runs = (Array.isArray(runsJson) ? runsJson : Object.values(runsJson)) as unknown as RunEnvelope[];
const byId = new Map(runs.map((r) => [r.run_id, r]));
type Ref = { run_id: string; operations: [string, number[], number[]][] };
const refs = reference as unknown as Ref[];

describe("circuit drawn from a record", () => {
  it("covers every QAOA run in the fixtures (ideal, gate, readout, gate + readout; 8 and 12 qubits)", () => {
    const qaoaRuns = runs.filter((r) => r.method === "qaoa" && r.record.outputs.qaoa?.parameters);
    expect(refs.map((r) => r.run_id).sort()).toEqual(qaoaRuns.map((r) => r.run_id).sort());
    expect(qaoaRuns.length).toBeGreaterThanOrEqual(7);
  });

  // check_circuits.py re-simulated each of these records (expectation matches the record) and saved
  // the operations PennyLane queued. The browser must produce exactly the same list.
  it.each(refs.map((r) => [r.run_id, r] as const))("%s: same operations as PennyLane", (runId, ref) => {
    const model = circuitFromRecord(byId.get(runId)!.record);
    if (!model.available) throw new Error(model.reason);
    const ops = executedOperations(model);
    expect(ops.map((o) => [o.name, o.wires])).toEqual(ref.operations.map(([name, wires]) => [name, wires]));
    ops.forEach((o, i) => {
      expect(o.params).toHaveLength(ref.operations[i][2].length);
      o.params.forEach((v, k) => expect(v).toBeCloseTo(ref.operations[i][2][k], 12));
    });
  });

  it("says why when there is nothing to draw", () => {
    const kmeans = runs.find((r) => r.method === "kmeans")!;
    expect(circuitFromRecord(kmeans.record)).toEqual({ available: false, reason: "not a QAOA run" });
    const qaoa = runs.find((r) => r.method === "qaoa")!.record;
    const noGraph = { ...qaoa, outputs: { ...qaoa.outputs, graph: undefined } } as typeof qaoa;
    expect(circuitFromRecord(noGraph)).toEqual({ available: false, reason: "the record has no graph weights" });
    const deep = { ...qaoa, outputs: { ...qaoa.outputs, qaoa: { ...qaoa.outputs.qaoa!, circuit: { ...qaoa.outputs.qaoa!.circuit, p: 10 } } } };
    expect(circuitFromRecord(deep)).toMatchObject({ available: false, reason: expect.stringMatching(/\d+ angles but depth p = 10 needs 20/) });
    const mismatch = { ...qaoa, outputs: { ...qaoa.outputs, qaoa: { ...qaoa.outputs.qaoa!, circuit: { ...qaoa.outputs.qaoa!.circuit,
      resources: { ...qaoa.outputs.qaoa!.circuit.resources, rzz_per_layer: 1 } } } } };
    expect(circuitFromRecord(mismatch)).toMatchObject({ available: false, reason: expect.stringMatching(/does not match its graph/) });
  });

  it("draws every operation in execution order on each qubit, never two in one cell", () => {
    for (const ref of refs) {
      const model = circuitFromRecord(byId.get(ref.run_id)!.record);
      if (!model.available) throw new Error(model.reason);
      const ops = executedOperations(model);
      const columns = layoutColumns(ops.map((o) => ({ wires: o.wires, section: sectionOf(model.gates[o.gate]) })), model.n);
      const lastColumn = new Array(model.n).fill(-1);
      const used = new Set<string>();
      ops.forEach((o, i) => {
        for (let w = Math.min(...o.wires); w <= Math.max(...o.wires); w++) {
          expect(used.has(`${columns[i]}:${w}`)).toBe(false);
          used.add(`${columns[i]}:${w}`);
        }
        for (const w of o.wires) {               // per-qubit order equals execution order
          expect(columns[i]).toBeGreaterThan(lastColumn[w]);
          lastColumn[w] = columns[i];
        }
      });
    }
  });
});
