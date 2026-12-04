// QAOA circuit drawing in a textbook / circuit-designer style (q[i] wires, gate tiles with a colour
// accent per gate family, dashed barriers between sections, numbered time steps, measurement boxes).
// The circuit itself comes from state/circuit.ts, which is checked gate-for-gate against PennyLane.
import { useMemo, useState } from "react";
import type { RunRecord } from "../api/types";
import { circuitFromRecord, executedOperations, layoutColumns, sectionOf, type Gate, type Operation } from "../state/circuit";
import { useSettings } from "../state/settings";

const ROW = 48;        // wire spacing
const TILE = 34;       // gate tile size
const COL = 50;        // column width for a gate
const NOISE_COL = 30;  // column width for a column holding only noise channels
const LEFT = 58;       // wire labels
const TOP = 30;        // section labels
const AXIS = 26;       // time-step numbers under the wires

/** Gate families, as circuit designers colour them: the accent is a left edge on a white tile. */
const FAMILY = {
  hadamard: { accent: "#d0613a" },
  rotation: { accent: "#7a2b52" },
  noise: { accent: "#d97706" },
} as const;

type Item = {
  kind: "H" | "RX" | "RZ" | "RZZ" | "CNOT" | "NOISE";
  wires: number[];
  angle: number | null;
  probability: number | null;
  gate: number;          // index into model.gates
};

function logicalItems(gates: Gate[]): Item[] {
  return gates.map((g, i) => ({ kind: g.kind, wires: g.wires, angle: g.angle, probability: null, gate: i }));
}

function executedItems(ops: Operation[], showNoise: boolean): Item[] {
  return ops.filter((op) => showNoise || op.name !== "DepolarizingChannel").map((op) => ({
    kind: op.name === "Hadamard" ? "H" : op.name === "IsingZZ" ? "RZZ" : op.name === "DepolarizingChannel" ? "NOISE"
      : (op.name as Item["kind"]),
    wires: op.wires, angle: op.name === "DepolarizingChannel" ? null : op.params[0] ?? null,
    probability: op.name === "DepolarizingChannel" ? op.params[0] : null, gate: op.gate,
  }));
}

/** Italic gate name with an optional subscript, e.g. R_X, as in textbook circuits. */
function TileLabel({ x, y, kind }: { x: number; y: number; kind: Item["kind"] }) {
  const [main, sub] = kind === "H" ? ["H", ""] : kind === "NOISE" ? ["D", ""] : ["R", kind.slice(1)];
  return (
    <text x={x} y={y + 5} textAnchor="middle" fontFamily="Georgia, 'Times New Roman', serif" fontStyle="italic"
      fontSize={kind === "NOISE" ? 12 : 15} fill="#1f2937">
      {main}{sub && <tspan fontSize={sub.length > 1 ? 8 : 10} dy={4}>{sub}</tspan>}
    </text>
  );
}

function Tile({ cx, cy, kind, active, small }: { cx: number; cy: number; kind: Item["kind"]; active: boolean; small?: boolean }) {
  const size = small ? 20 : TILE;
  const accent = kind === "H" ? FAMILY.hadamard.accent : kind === "NOISE" ? FAMILY.noise.accent : FAMILY.rotation.accent;
  return (
    <g>
      <rect x={cx - size / 2} y={cy - size / 2} width={size} height={size} fill="white"
        stroke={active ? "#111827" : "#9ca3af"} strokeWidth={active ? 1.5 : 1} />
      <rect x={cx - size / 2} y={cy - size / 2} width={small ? 3 : 4} height={size} fill={accent} />
      <TileLabel x={cx + (small ? 1 : 2)} y={cy} kind={kind} />
    </g>
  );
}

/** The QAOA circuit this run simulated, drawn from its own record. */
export function CircuitDiagram({ record }: { record: RunRecord }) {
  const { display } = useSettings();
  const model = useMemo(() => circuitFromRecord(record), [record]);
  const ops = useMemo(() => (model.available ? executedOperations(model) : []), [model]);
  const [view, setView] = useState<"logical" | "executed">("logical");
  const [showNoise, setShowNoise] = useState(true);
  const [active, setActive] = useState<number | null>(null);

  const items = useMemo(() => {
    if (!model.available) return [];
    return view === "logical" ? logicalItems(model.gates) : executedItems(ops, showNoise);
  }, [model, ops, view, showNoise]);
  const columns = useMemo(() => (model.available
    ? layoutColumns(items.map((it) => ({ wires: it.wires, section: sectionOf(model.gates[it.gate]) })), model.n) : []),
  [model, items]);

  if (!model.available) return <p className="text-sm text-muted-foreground">No circuit to draw: {model.reason}.</p>;
  const { n, p, gates } = model;
  const fmt = (v: number) => v.toFixed(display.decimals);
  const executedDiffers = !!model.gateNoise;      // without gate noise, the logical circuit is what ran

  // Geometry: variable column widths (narrow for noise-only columns), barriers between sections.
  const nColumns = Math.max(...columns) + 1;
  const widths = Array.from({ length: nColumns }, () => NOISE_COL);
  items.forEach((it, i) => { if (it.kind !== "NOISE") widths[columns[i]] = COL; });
  const sections: { label: string; from: number; to: number }[] = [];
  items.forEach((it, i) => {
    const label = sectionOf(gates[it.gate]);
    const last = sections[sections.length - 1];
    if (last?.label === label) last.to = Math.max(last.to, columns[i]);
    else sections.push({ label, from: columns[i], to: columns[i] });
  });
  const GAP = 18;                                  // room for a dashed barrier between sections
  const sectionStart = new Set(sections.slice(1).map((s) => s.from));
  const starts: number[] = [];
  widths.forEach((_, c) => starts.push((c === 0 ? LEFT : starts[c - 1] + widths[c - 1]) + (sectionStart.has(c) ? GAP : 0)));
  const x = (c: number) => starts[c] + widths[c] / 2;
  const y = (wire: number) => TOP + wire * ROW + ROW / 2;
  const right = starts[nColumns - 1] + widths[nColumns - 1] + 24;
  const measureX = right + 18;
  const width = measureX + 32;
  const height = TOP + n * ROW + AXIS;
  const hovered = active === null ? null : items[active];
  const zzPerLayer = gates.filter((g) => g.kind === "RZZ").length / p;
  // Short names fit even one-column sections; the legend explains them.
  const sectionText = (label: string) => {
    const layer = label.match(/\d+/)?.[0];
    if (label.startsWith("U_C")) return `cost  U_C(γ${layer})`;
    if (label.startsWith("U_B")) return `mixer  U_B(β${layer})`;
    return "|+⟩";
  };

  return (
    <figure className="space-y-3">
      <figcaption className="text-sm text-muted-foreground">
        {n} qubits (q[i] = sample i), depth p = {p}: Hadamards, then per layer {zzPerLayer} R<sub>ZZ</sub> cost rotations
        (one per pair with J ≠ 0) and {n} R<sub>X</sub> mixers, then measurement. Angles from the θ final sampling used
        ({model.thetaSource === "fixed" ? "frozen" : "optimized"}): {model.thetaNames.map((name, i) => `${name} = ${fmt(model.theta[i])}`).join(", ")}.
      </figcaption>

      {executedDiffers && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <div role="radiogroup" aria-label="Circuit view" className="inline-flex rounded-lg bg-muted p-[3px]">
            {([["logical", "Logical gates"], ["executed", "As executed (with noise)"]] as const).map(([value, label]) => (
              <button key={value} type="button" role="radio" aria-checked={view === value} onClick={() => { setView(value); setActive(null); }}
                className={`press rounded-md px-3 py-1 ${view === value ? "bg-card font-medium shadow-sm" : "text-muted-foreground hover:text-foreground"}`}>
                {label}
              </button>
            ))}
          </div>
          {view === "executed" && (
            <label className="flex items-center gap-2">
              <input type="checkbox" className="size-4 accent-primary" checked={showNoise} onChange={(e) => setShowNoise(e.target.checked)} />
              Show noise channels
            </label>
          )}
        </div>
      )}

      <div className="relative max-w-full overflow-x-auto rounded-lg border bg-white" onPointerLeave={() => setActive(null)}>
        <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" className="block"
          aria-label={`QAOA circuit${view === "executed" ? " as executed" : ""}: ${n} qubits, ${p} layer${p === 1 ? "" : "s"}, ${items.length} operations drawn. The full operation list is a table below.`}>
          {/* section labels and dashed barriers */}
          {sections.map((s, k) => (
            <g key={s.label + s.from}>
              <text x={starts[s.from]} y={18} fontSize={11} fill="#6b7280" fontFamily="ui-sans-serif, system-ui">{sectionText(s.label)}</text>
              {k > 0 && <line x1={starts[s.from] - GAP / 2} x2={starts[s.from] - GAP / 2} y1={TOP + 4} y2={TOP + n * ROW - 4}
                stroke="#374151" strokeDasharray="4 4" strokeWidth={1} />}
            </g>
          ))}
          {/* wires, labels, measurement */}
          {Array.from({ length: n }, (_, wire) => (
            <g key={wire}>
              <text x={8} y={y(wire) + 5} fontSize={14} fontFamily="ui-monospace, Menlo, monospace" fill="#374151">q[{wire}]</text>
              <line x1={LEFT - 6} x2={measureX - 14} y1={y(wire)} y2={y(wire)} stroke="#9ca3af" strokeWidth={1} />
              <rect x={measureX - 14} y={y(wire) - 14} width={28} height={28} rx={2} fill="#facc15" />
              <path d={`M ${measureX - 8} ${y(wire) + 6} A 8 8 0 0 1 ${measureX + 8} ${y(wire) + 6}`} fill="none" stroke="#1f2937" strokeWidth={1.4} />
              <line x1={measureX} y1={y(wire) + 6} x2={measureX + 6} y2={y(wire) - 6} stroke="#1f2937" strokeWidth={1.4} />
              {model.readoutNoise && <circle cx={measureX + 14} cy={y(wire) - 14} r={4} fill={FAMILY.noise.accent} stroke="white" />}
            </g>
          ))}
          {/* time-step axis */}
          {widths.map((_, c) => (
            <g key={c}>
              <text x={x(c)} y={TOP + n * ROW + 18} fontSize={10} fill="#9ca3af" textAnchor="middle" fontFamily="ui-monospace, Menlo, monospace">{c + 1}</text>
            </g>
          ))}
          {/* operations */}
          {items.map((it, i) => {
            const cx = x(columns[i]);
            const on = active === i;
            const [a, b] = it.wires;
            let body;
            if (it.kind === "CNOT") {
              body = (
                <>
                  <line x1={cx} x2={cx} y1={y(a)} y2={y(b)} stroke="#6b7280" strokeWidth={on ? 2 : 1.2} />
                  <circle cx={cx} cy={y(a)} r={4.5} fill="#6b7280" />
                  <circle cx={cx} cy={y(b)} r={10} fill="white" stroke="#6b7280" strokeWidth={1.2} />
                  <line x1={cx - 10} x2={cx + 10} y1={y(b)} y2={y(b)} stroke="#6b7280" strokeWidth={1.2} />
                  <line x1={cx} x2={cx} y1={y(b) - 10} y2={y(b) + 10} stroke="#6b7280" strokeWidth={1.2} />
                </>
              );
            } else if (it.kind === "RZZ") {
              body = (
                <>
                  <line x1={cx} x2={cx} y1={y(a)} y2={y(b)} stroke="#6b7280" strokeWidth={on ? 2 : 1.2} />
                  <circle cx={cx} cy={y(a)} r={4.5} fill="#6b7280" />
                  <Tile cx={cx} cy={y(b)} kind="RZZ" active={on} />
                </>
              );
            } else {
              body = <Tile cx={cx} cy={y(a)} kind={it.kind} active={on} small={it.kind === "NOISE"} />;
            }
            const lo = Math.min(...it.wires);
            const hi = Math.max(...it.wires);
            return (
              <g key={i} onPointerEnter={() => setActive(i)} className="cursor-default">
                {body}
                <rect x={cx - widths[columns[i]] / 2} y={y(lo) - ROW / 2} width={widths[columns[i]]} height={(hi - lo + 1) * ROW} fill="transparent" />
              </g>
            );
          })}
        </svg>
        {hovered && (
          <div role="tooltip" className="pointer-events-none absolute z-10 rounded-md border bg-popover px-2 py-1 text-xs shadow-md"
            style={{ left: x(columns[active!]) + 22, top: y(Math.min(...hovered.wires)) - 10 }}>
            <span className="font-medium">{hovered.kind === "NOISE" ? "Depolarizing channel" : hovered.kind === "RZZ" ? "R_ZZ (IsingZZ)" : hovered.kind}</span>
            <span className="text-muted-foreground"> on q[{hovered.wires.join("], q[")}]</span>
            {hovered.angle !== null && <span className="block tabular">angle {fmt(hovered.angle)} rad</span>}
            {hovered.probability !== null && <span className="block tabular">p = {hovered.probability}</span>}
            <span className="block font-mono text-muted-foreground">from {gates[hovered.gate].name}
              {gates[hovered.gate].coefficient !== null && <> · J = {fmt(gates[hovered.gate].coefficient!)}</>}</span>
          </div>
        )}
      </div>

      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground" aria-label="Circuit legend">
        <li><span className="font-medium text-foreground">H</span> Hadamard (start in |+⟩)</li>
        <li><span className="font-medium text-foreground">R<sub>ZZ</sub></span> = e<sup>−iγJ<sub>ij</sub>Z<sub>i</sub>Z<sub>j</sub></sup> on the two joined qubits, J<sub>ij</sub> = (λ − w<sub>ij</sub>)/2</li>
        <li><span className="font-medium text-foreground">R<sub>X</sub></span>(2β) = e<sup>−iβX</sup> mixer{p === 1 ? `, angle ${fmt(2 * model.theta[1])} on every qubit` : ""}</li>
        <li>Sections: |+⟩ start, then per layer the cost U<sub>C</sub>(γ) and the mixer U<sub>B</sub>(β), split by dashed barriers; numbers below are time steps</li>
        {view === "executed" && <li><span className="font-medium text-foreground">●–⊕</span> CNOT (R<sub>ZZ</sub> runs as CNOT · R<sub>Z</sub> · CNOT under gate noise)</li>}
        {view === "executed" && model.gateNoise && showNoise && <li><span className="font-medium text-foreground">D</span> depolarizing channel: p = {model.gateNoise.oneQubit} after a one-qubit gate, {model.gateNoise.perWireTwoQubit} per wire after a CNOT</li>}
        {model.readoutNoise && <li><span className="mr-1 inline-block size-2 rounded-full align-middle" style={{ background: FAMILY.noise.accent }} aria-hidden="true" />readout error on the measurement</li>}
        {view === "logical" && model.gateNoise && <li>Gate noise acts after every executed gate: choose “As executed” to see where.</li>}
      </ul>

      <details className="text-sm">
        <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Operations as a table ({ops.length}, in execution order)</summary>
        <div className="mt-2 max-h-72 overflow-auto rounded-md border">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-muted text-left text-xs text-muted-foreground">
              <tr><th scope="col" className="px-3 py-1.5">#</th><th scope="col" className="px-3 py-1.5">Operation</th><th scope="col" className="px-3 py-1.5">Qubits</th>
                <th scope="col" className="px-3 py-1.5 text-right">Parameter</th><th scope="col" className="px-3 py-1.5">Gate</th></tr>
            </thead>
            <tbody>
              {ops.map((op, i) => (
                <tr key={i} className="border-t">
                  <td className="tabular px-3 py-1 text-muted-foreground">{i + 1}</td><td className="px-3 py-1">{op.name}</td>
                  <td className="px-3 py-1">{op.wires.join(", ")}</td>
                  <td className="tabular px-3 py-1 text-right">{op.params.length === 0 ? "—" : op.name === "DepolarizingChannel" ? `p = ${op.params[0]}` : fmt(op.params[0])}</td>
                  <td className="px-3 py-1 font-mono text-xs text-muted-foreground">{gates[op.gate].name}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
