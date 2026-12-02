// The QAOA circuit a run actually simulated, rebuilt from its own record.
// Mirrors quantum_clustering (objective.to_ising, qaoa.QAOACircuit.apply, noise.GateNoise.apply):
//   J_ij = (λ − w_ij) / 2 for i < j (h = 0); terms with J = 0 are skipped;
//   H on every wire; then per layer l: IsingZZ(2·γ_l·J_ij) for each pair in row-major i < j order,
//   then RX(2·β_l) on every wire; θ is the one final sampling used (outputs.qaoa.parameters).
//   With gate noise, every gate is followed by DepolarizingChannel on each of its wires
//   (p₁ after one-qubit gates, p₂ per wire after two-qubit gates, skipped when 0), and IsingZZ
//   is executed as CNOT · noise · RZ(target) · noise · CNOT · noise.
// scripts/check_circuits.py re-simulates every fixture record from these same fields, checks the
// expectation against the record, and saves PennyLane's queued operations; circuit.test.ts requires
// executedOperations() to reproduce them exactly.
import type { RunRecord } from "../api/types";

export type GateKind = "H" | "RZ" | "RZZ" | "RX";

export interface Gate {
  kind: GateKind;
  wires: number[];
  /** Layer index, or −1 for the initial Hadamards. */
  layer: number;
  /** Rotation angle in radians (null for H). */
  angle: number | null;
  /** Ising coefficient behind the angle (J_ij), for the explanation. */
  coefficient: number | null;
  /** Python's expanded gate name, e.g. l0_RZZ_0_1. */
  name: string;
}

/** One operation exactly as PennyLane queues it. */
export interface Operation {
  name: "Hadamard" | "IsingZZ" | "RZ" | "RX" | "CNOT" | "DepolarizingChannel";
  wires: number[];
  params: number[];
  /** Index of the logical gate it belongs to. */
  gate: number;
}

export interface CircuitModel {
  n: number;
  p: number;
  theta: number[];
  thetaNames: string[];
  thetaSource: "fixed" | "optimized";
  sampleIds: string[];
  gates: Gate[];
  /** Depolarizing probabilities when gate noise was simulated. */
  gateNoise: { oneQubit: number; perWireTwoQubit: number } | null;
  readoutNoise: boolean;
}

type Unavailable = { available: false; reason: string };

export function circuitFromRecord(record: RunRecord): ({ available: true } & CircuitModel) | Unavailable {
  const qaoa = record.outputs.qaoa;
  const graph = (record.outputs as { graph?: { weights?: number[][]; sample_ids?: string[] } }).graph;
  const penalty = (record.configuration as { qaoa?: { penalty?: number } }).qaoa?.penalty;
  if (!qaoa) return { available: false, reason: "not a QAOA run" };
  if (!graph?.weights) return { available: false, reason: "the record has no graph weights" };
  if (typeof penalty !== "number") return { available: false, reason: "the record has no penalty" };
  const parameters = record.configuration.parameters;
  // The θ that final sampling used; for frozen-angle runs it equals parameters.fixed.
  const theta = qaoa.parameters ?? (parameters?.mode === "fixed" ? parameters.fixed : null);
  const p = qaoa.circuit.p;
  if (!theta) return { available: false, reason: "the run ended before it had circuit angles" };
  if (theta.length !== 2 * p) {
    return { available: false, reason: `the record has ${theta.length} angles but depth p = ${p} needs ${2 * p}, so the circuit cannot be drawn faithfully` };
  }
  const w = graph.weights;
  const n = w.length;
  if (w.some((row) => row.length !== n)) return { available: false, reason: "the graph weights are not a square matrix" };

  const terms: { wires: number[]; coefficient: number }[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const J = (penalty - w[i][j]) / 2;
      if (J !== 0) terms.push({ wires: [i, j], coefficient: J });
    }
  }
  // Never draw a guess: the rebuilt circuit must agree with the record's own resource counts.
  const resources = qaoa.circuit.resources;
  if (resources.qubits !== n || resources.rzz_per_layer !== terms.length) {
    return { available: false, reason: `the record's circuit (${resources.qubits} qubits, ${resources.rzz_per_layer} ZZ per layer) does not match its graph (${n} qubits, ${terms.length} pairs)` };
  }
  const gates: Gate[] = Array.from({ length: n }, (_, wire) => ({
    kind: "H" as const, wires: [wire], layer: -1, angle: null, coefficient: null, name: `H_${wire}`,
  }));
  for (let layer = 0; layer < p; layer++) {
    const [gamma, beta] = [theta[2 * layer], theta[2 * layer + 1]];
    for (const t of terms) {
      gates.push({ kind: "RZZ", wires: t.wires, layer, angle: 2 * t.coefficient * gamma, coefficient: t.coefficient,
        name: `l${layer}_RZZ_${t.wires.join("_")}` });
    }
    for (let wire = 0; wire < n; wire++) {
      gates.push({ kind: "RX", wires: [wire], layer, angle: 2 * beta, coefficient: null, name: `l${layer}_RX_${wire}` });
    }
  }
  const noise = record.configuration.execution?.noise;
  return {
    available: true, n, p, theta, thetaNames: parameters?.names ?? qaoa.circuit.parameter_names ?? [],
    thetaSource: parameters?.mode === "fixed" ? "fixed" : "optimized",
    sampleIds: graph.sample_ids ?? record.sample_ids, gates,
    gateNoise: noise?.gate ? { oneQubit: noise.gate.after_one_qubit, perWireTwoQubit: noise.gate.per_wire_after_two_qubit } : null,
    readoutNoise: !!noise?.readout,
  };
}

/** The operations the simulator executed, in order (QAOACircuit.apply with GateNoise.apply). */
export function executedOperations(model: CircuitModel): Operation[] {
  const ops: Operation[] = [];
  const noise = model.gateNoise;
  const channel = (wires: number[], gate: number) => {
    if (!noise) return;
    const probability = wires.length === 1 ? noise.oneQubit : noise.perWireTwoQubit;
    if (probability) for (const wire of wires) ops.push({ name: "DepolarizingChannel", wires: [wire], params: [probability], gate });
  };
  model.gates.forEach((g, i) => {
    if (g.kind === "H") {
      ops.push({ name: "Hadamard", wires: g.wires, params: [], gate: i });
    } else if (g.kind === "RZZ" && noise) {
      ops.push({ name: "CNOT", wires: g.wires, params: [], gate: i });
      channel(g.wires, i);
      ops.push({ name: "RZ", wires: [g.wires[1]], params: [g.angle!], gate: i });
      channel([g.wires[1]], i);
      ops.push({ name: "CNOT", wires: g.wires, params: [], gate: i });
    } else {
      ops.push({ name: g.kind === "RZZ" ? "IsingZZ" : g.kind, wires: g.wires, params: [g.angle!], gate: i });
    }
    channel(g.wires, i);
  });
  return ops;
}

/**
 * Drawing columns. Each item goes in the first column after every earlier item on the wires it
 * spans (a two-qubit gate also blocks the wires its line crosses), so the order on every wire is
 * exactly the execution order; nothing is reordered. A new section (initial state, a layer's cost,
 * a layer's mixer) starts after everything before it.
 */
export function layoutColumns(items: { wires: number[]; section: string }[], n: number): number[] {
  const nextFree = new Array<number>(n).fill(0);
  let barrier = 0;
  let section: string | null = null;
  return items.map((item) => {
    if (item.section !== section) { barrier = Math.max(...nextFree); section = item.section; }
    const lo = Math.min(...item.wires);
    const hi = Math.max(...item.wires);
    let column = barrier;
    for (let wire = lo; wire <= hi; wire++) column = Math.max(column, nextFree[wire]);
    for (let wire = lo; wire <= hi; wire++) nextFree[wire] = column + 1;
    return column;
  });
}

export function sectionOf(gate: Gate): string {
  return gate.layer < 0 ? "|+⟩ⁿ" : gate.kind === "RX" ? `U_B(β${gate.layer})` : `U_C(γ${gate.layer})`;
}
