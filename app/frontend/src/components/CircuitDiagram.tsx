import { useMemo, useState } from "react";
import type { RunRecord } from "../api/types";
import { circuitFromRecord, executedOperations, layoutColumns, sectionOf, type Operation } from "../state/circuit";
import { useSettings } from "../state/settings";

const RH = 30;      // wire spacing
const LEFT = 44;    // wire labels
const TOP = 34;     // section labels
const BOX = 20;
const GATE_W = 30;  // column width for a gate
const NOISE_W = 14; // column width when a column holds only noise channels

const BOX_STYLE: Partial<Record<Operation["name"], { fill: string; text: string; label: string }>> = {
  Hadamard: { fill: "var(--muted)", text: "var(--foreground)", label: "H" },
  IsingZZ: { fill: "var(--primary)", text: "var(--primary-foreground)", label: "ZZ" },
  RZ: { fill: "var(--primary)", text: "var(--primary-foreground)", label: "RZ" },
  RX: { fill: "var(--secondary)", text: "var(--secondary-foreground)", label: "RX" },
};

/** The circuit this run simulated: every operation the simulator executed, in order, noise included. */
export function CircuitDiagram({ record }: { record: RunRecord }) {
  const { display } = useSettings();
  const model = useMemo(() => circuitFromRecord(record), [record]);
  const ops = useMemo(() => (model.available ? executedOperations(model) : []), [model]);
  const columns = useMemo(() => (model.available
    ? layoutColumns(ops.map((op) => ({ wires: op.wires, section: sectionOf(model.gates[op.gate]) })), model.n) : []), [model, ops]);
  const [active, setActive] = useState<number | null>(null);

  if (!model.available) return <p className="text-sm text-muted-foreground">No circuit to draw: {model.reason}.</p>;
  const { n, p, gates } = model;
  const fmt = (v: number) => v.toFixed(display.decimals);

  // Column widths: narrow when a column holds only noise channels.
  const nColumns = Math.max(...columns) + 1;
  const widths = Array.from({ length: nColumns }, () => NOISE_W);
  ops.forEach((op, i) => { if (op.name !== "DepolarizingChannel") widths[columns[i]] = GATE_W; });
  const starts = widths.reduce<number[]>((acc, _w, c) => [...acc, c === 0 ? LEFT : acc[c - 1] + widths[c - 1]], []);
  const x = (c: number) => starts[c] + widths[c] / 2;
  const measureX = starts[nColumns - 1] + widths[nColumns - 1] + 40;   // room for one-column section labels
  const width = measureX + GATE_W;
  const height = TOP + n * RH;
  const y = (wire: number) => TOP + wire * RH + RH / 2;

  const sections: { label: string; from: number; to: number }[] = [];
  ops.forEach((op, i) => {
    const label = sectionOf(gates[op.gate]);
    const last = sections[sections.length - 1];
    if (last?.label === label) last.to = Math.max(last.to, columns[i]);
    else sections.push({ label, from: columns[i], to: columns[i] });
  });
  const hovered = active === null ? null : ops[active];
  const zzPerLayer = gates.filter((g) => g.kind === "RZZ").length / p;
  const channels = ops.filter((op) => op.name === "DepolarizingChannel").length;

  return (
    <figure className="space-y-3">
      <figcaption className="text-sm text-muted-foreground">
        {n} qubits (qubit i = sample i), p = {p}: H on every qubit, then per layer {zzPerLayer} ZZ cost rotations
        (one per pair with J ≠ 0) and {n} RX mixers, then measurement of every qubit
        {model.gateNoise ? "; with gate noise each ZZ runs as CNOT · RZ · CNOT and every gate is followed by a depolarizing channel" : ""}.
        Angles from the θ final sampling used ({model.thetaSource === "fixed" ? "frozen" : "optimized"}): {model.thetaNames.map((name, i) => `${name} = ${fmt(model.theta[i])}`).join(", ")}.
      </figcaption>
      <div className="relative max-w-full overflow-x-auto rounded-lg border bg-card" onPointerLeave={() => setActive(null)}>
        <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" className="block"
          aria-label={`QAOA circuit as executed: ${n} qubits, ${p} layer${p === 1 ? "" : "s"}, ${ops.length - channels} gates${channels ? ` and ${channels} noise channels` : ""}. The operation list is available as a table below.`}>
          {sections.map((s) => {
            const narrow = s.to - s.from < 2;
            return (
              <g key={s.label + s.from}>
                <rect x={starts[s.from] + 1} y={4} width={starts[s.to] + widths[s.to] - starts[s.from] - 2} height={height - 8} rx={6}
                  fill={s.label.startsWith("U_C") ? "var(--primary)" : "var(--muted-foreground)"} opacity={0.05} />
                <text x={narrow ? starts[s.from] + 3 : (starts[s.from] + starts[s.to] + widths[s.to]) / 2} y={20}
                  textAnchor={narrow ? "start" : "middle"} fontSize={11} fill="var(--muted-foreground)">{s.label}</text>
              </g>
            );
          })}
          {Array.from({ length: n }, (_, wire) => (
            <g key={wire}>
              <text x={6} y={y(wire) + 4} fontSize={11} fontFamily="var(--font-mono)" fill="var(--muted-foreground)">q{wire}</text>
              <line x1={LEFT - 4} x2={measureX} y1={y(wire)} y2={y(wire)} stroke="var(--border)" strokeWidth={1.5} />
              <rect x={measureX - BOX / 2} y={y(wire) - BOX / 2} width={BOX} height={BOX} rx={3} fill="var(--card)" stroke="var(--foreground)" />
              <path d={`M ${measureX - 6} ${y(wire) + 4} A 6 6 0 0 1 ${measureX + 6} ${y(wire) + 4}`} fill="none" stroke="var(--foreground)" />
              <line x1={measureX} y1={y(wire) + 4} x2={measureX + 5} y2={y(wire) - 5} stroke="var(--foreground)" />
              {model.readoutNoise && <circle cx={measureX + BOX / 2} cy={y(wire) - BOX / 2} r={3.5} fill="var(--highlight)" stroke="var(--card)" />}
            </g>
          ))}
          {ops.map((op, i) => {
            const cx = x(columns[i]);
            const on = active === i;
            const lo = Math.min(...op.wires);
            const hi = Math.max(...op.wires);
            const ring = on ? "var(--foreground)" : "transparent";
            let body;
            if (op.name === "DepolarizingChannel") {
              body = <rect x={cx - 4.5} y={y(lo) - 4.5} width={9} height={9} transform={`rotate(45 ${cx} ${y(lo)})`} fill="var(--highlight)" stroke={ring} strokeWidth={2} />;
            } else if (op.name === "CNOT") {
              const [control, target] = op.wires;
              body = (
                <>
                  <line x1={cx} x2={cx} y1={y(control)} y2={y(target) + (target > control ? 8 : -8)} stroke="var(--foreground)" strokeWidth={on ? 2.5 : 1.5} />
                  <circle cx={cx} cy={y(control)} r={4} fill="var(--foreground)" />
                  <circle cx={cx} cy={y(target)} r={8} fill="var(--card)" stroke="var(--foreground)" strokeWidth={1.5} />
                  <line x1={cx - 8} x2={cx + 8} y1={y(target)} y2={y(target)} stroke="var(--foreground)" strokeWidth={1.5} />
                  <line x1={cx} x2={cx} y1={y(target) - 8} y2={y(target) + 8} stroke="var(--foreground)" strokeWidth={1.5} />
                </>
              );
            } else {
              const style = BOX_STYLE[op.name]!;
              body = (
                <>
                  {op.wires.length === 2 && <line x1={cx} x2={cx} y1={y(lo)} y2={y(hi)} stroke="var(--primary)" strokeWidth={on ? 3 : 1.5} />}
                  {op.wires.map((wire) => (
                    <g key={wire}>
                      <rect x={cx - BOX / 2} y={y(wire) - BOX / 2} width={BOX} height={BOX} rx={3} fill={style.fill} stroke={ring} strokeWidth={2} />
                      <text x={cx} y={y(wire) + 3.5} textAnchor="middle" fontSize={op.name === "Hadamard" ? 11 : 8.5} fontWeight={600} fill={style.text}>{style.label}</text>
                    </g>
                  ))}
                </>
              );
            }
            return (
              <g key={i} onPointerEnter={() => setActive(i)} className="cursor-default">
                {body}
                <rect x={cx - widths[columns[i]] / 2} y={y(lo) - RH / 2} width={widths[columns[i]]} height={(hi - lo + 1) * RH} fill="transparent" />
              </g>
            );
          })}
        </svg>
        {hovered && (
          <div role="tooltip" className="pointer-events-none absolute z-10 rounded-md border bg-popover px-2 py-1 text-xs shadow-md"
            style={{ left: x(columns[active!]) + 16, top: y(Math.min(...hovered.wires)) - 8 }}>
            <span className="font-medium">{hovered.name}</span> <span className="text-muted-foreground">on q{hovered.wires.join(", q")}</span>
            {hovered.name === "DepolarizingChannel"
              ? <span className="block tabular">p = {hovered.params[0]}</span>
              : hovered.params.length > 0 && <span className="block tabular">angle {fmt(hovered.params[0])} rad</span>}
            <span className="block font-mono text-muted-foreground">from {gates[hovered.gate].name}
              {gates[hovered.gate].coefficient !== null && <> · J = {fmt(gates[hovered.gate].coefficient!)}</>}</span>
          </div>
        )}
      </div>
      <ul className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted-foreground" aria-label="Circuit legend">
        <li><span className="font-medium text-foreground">ZZ</span> IsingZZ(2γJ<sub>ij</sub>) = e<sup>−iγJ<sub>ij</sub>Z<sub>i</sub>Z<sub>j</sub></sup>, J<sub>ij</sub> = (λ − w<sub>ij</sub>)/2</li>
        <li><span className="font-medium text-foreground">RX</span> RX(2β) = e<sup>−iβX</sup></li>
        {model.gateNoise && <li><span className="mr-1 inline-block size-2 rotate-45 bg-highlight align-middle" aria-hidden="true" />depolarizing channel: p = {model.gateNoise.oneQubit} after a one-qubit gate, {model.gateNoise.perWireTwoQubit} per wire after a CNOT</li>}
        {model.readoutNoise && <li><span className="mr-1 inline-block size-2 rounded-full bg-highlight align-middle" aria-hidden="true" />readout error, applied to the measured distribution before sampling</li>}
        <li>q<sub>i</sub> is the record's i-th sample{model.sampleIds[0] ? ` (q0 = sample ${model.sampleIds[0]})` : ""}; bit strings read q0 first</li>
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
