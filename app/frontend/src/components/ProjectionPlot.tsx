import { useMemo, useState } from "react";
import type { DisplayProjection } from "../api/types";
import { CLUSTER_STYLE } from "./common";
import { clusterLabel, type ClusterName } from "../state/clusters";

const SIZE = 320;
const PAD = 24;

interface Props {
  projection: DisplayProjection;
  sampleIds: string[];
  labels: number[] | null;
  /** Reference diagnoses aligned by ID; shown only on request, as evaluation data. */
  references: Record<string, string> | null;
  /** "Mostly benign" etc. by cluster label (state/clusters.ts); "Cluster 0" without it. */
  names?: Map<number, ClusterName>;
}

/** Scatter of the labelled display projection, with hover/focus tooltips and a table view. */
export function ProjectionPlot({ projection, sampleIds, labels, references, names = new Map() }: Props) {
  const [showReference, setShowReference] = useState(false);
  const [active, setActive] = useState<number | null>(null);

  // Positions and cluster labels depend only on the data, not on hover state.
  const points = useMemo(() => {
    const { coordinates, sample_ids: ids } = projection;
    if (!projection.available || !coordinates || !ids) return null;
    const labelById = new Map(sampleIds.map((id, i) => [id, labels ? labels[i] : null]));
    const xs = coordinates.map((c) => c[0]);
    const ys = coordinates.map((c) => c[1]);
    const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return coordinates.map(([x, y], i) => ({
      id: ids[i], x, y,
      cx: PAD + ((x - minX) / (maxX - minX || 1)) * (SIZE - 2 * PAD),
      cy: SIZE - PAD - ((y - minY) / (maxY - minY || 1)) * (SIZE - 2 * PAD),
      label: labelById.get(ids[i]) ?? null,
    }));
  }, [projection, sampleIds, labels]);

  if (!points) {
    return <p className="text-sm text-muted-foreground">No display projection: {projection.reason ?? "not available for this run"}.</p>;
  }
  const reference = (id: string) => (showReference && references ? references[id] : null);
  const describe = (p: (typeof points)[number]) =>
    `Sample ${p.id}, ${clusterLabel(names, p.label)}${reference(p.id) ? `, reference ${reference(p.id)}` : ""}`;
  const hovered = active === null ? null : points[active];

  return (
    <figure className="space-y-3">
      <figcaption className="text-sm text-muted-foreground">{projection.label}</figcaption>
      <div className="relative inline-block max-w-full" onPointerLeave={() => setActive(null)}>
        <svg viewBox={`0 0 ${SIZE} ${SIZE}`} width={SIZE} height={SIZE} role="group" className="h-auto max-w-full rounded-lg bg-muted/60"
          aria-label={`Display projection of ${points.length} samples; marker shape and colour show the cluster. Points are focusable.`}>
          {points.map((p, i) => {
            const style = p.label === null ? null : CLUSTER_STYLE[p.label % 2];
            const fill = style?.color ?? "var(--muted-foreground)";
            const ring = active === i ? "var(--foreground)" : "var(--card)";
            return (
              <g key={p.id} tabIndex={0} role="img" aria-label={describe(p)} className="cursor-default outline-none [&:focus-visible>.point-hit]:stroke-ring [&:focus-visible>.point-hit]:[stroke-width:3]"
                onPointerEnter={() => setActive(i)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
                {style?.shape === "square" ? (
                  <rect x={p.cx - 5.5} y={p.cy - 5.5} width={11} height={11} rx={2} fill={fill} stroke={ring} strokeWidth={2} />
                ) : (
                  <circle cx={p.cx} cy={p.cy} r={6} fill={fill} stroke={ring} strokeWidth={2} />
                )}
                <circle cx={p.cx} cy={p.cy} r={12} fill="transparent" className="point-hit" />
                {reference(p.id) && <text x={p.cx + 8} y={p.cy + 4} fontSize={10} fill="var(--foreground)">{reference(p.id)}</text>}
              </g>
            );
          })}
        </svg>
        {hovered && (
          <div role="tooltip" className="pointer-events-none absolute z-10 flex flex-col rounded-md border bg-popover px-2 py-1 text-xs shadow-md"
            style={{ left: `${(hovered.cx / SIZE) * 100}%`, top: `${(hovered.cy / SIZE) * 100}%`, transform: "translate(14px, -50%)" }}>
            <strong>{clusterLabel(names, hovered.label)}</strong>
            <span className="font-mono text-muted-foreground">Sample {hovered.id}</span>
            {reference(hovered.id) && <span className="text-muted-foreground">Reference {reference(hovered.id)}</span>}
          </div>
        )}
      </div>
      <ul className="flex flex-wrap gap-4 text-xs text-muted-foreground" aria-label="Legend">
        {CLUSTER_STYLE.map((s, i) => (
          <li key={s.shape} className="inline-flex items-center gap-1.5">
            <span className={s.shape === "square" ? "size-2.5 rounded-[2px]" : "size-2.5 rounded-full"} style={{ background: s.color }} aria-hidden="true" />
            {clusterLabel(names, i)} ({s.shape})
          </li>
        ))}
      </ul>
      {references && (
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" className="size-4 accent-primary" checked={showReference} onChange={(e) => setShowReference(e.target.checked)} />
          Show each sample's diagnosis (the answer key; never used for clustering)
        </label>
      )}
      <details className="text-sm">
        <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Coordinates as a table</summary>
        <div className="mt-2 max-h-64 overflow-auto rounded-md border">
          <table className="w-full text-sm">
            <thead className="bg-muted text-left"><tr><th scope="col" className="px-3 py-1.5">Sample</th><th scope="col" className="px-3 py-1.5">x</th><th scope="col" className="px-3 py-1.5">y</th><th scope="col" className="px-3 py-1.5">Cluster</th></tr></thead>
            <tbody>
              {points.map((p) => (
                <tr key={p.id} className="border-t"><td className="px-3 py-1 font-mono">{p.id}</td><td className="tabular px-3 py-1">{p.x.toFixed(3)}</td><td className="tabular px-3 py-1">{p.y.toFixed(3)}</td><td className="px-3 py-1">{clusterLabel(names, p.label)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}
