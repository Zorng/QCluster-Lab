import { useMemo, useState } from "react";
import type { DisplayProjection } from "../api/types";
import { CLUSTER_STYLE } from "./common";

const SIZE = 320;
const PAD = 24;

interface Props {
  projection: DisplayProjection;
  sampleIds: string[];
  labels: number[] | null;
  /** Reference diagnoses aligned by ID; shown only on request, as evaluation data. */
  references: Record<string, string> | null;
}

/** Scatter of the labelled display projection, with hover/focus tooltips and a table view. */
export function ProjectionPlot({ projection, sampleIds, labels, references }: Props) {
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
    return <p className="muted">No display projection: {projection.reason ?? "not available for this run"}.</p>;
  }
  const reference = (id: string) => (showReference && references ? references[id] : null);
  const describe = (p: (typeof points)[number]) =>
    `Sample ${p.id}, cluster ${p.label ?? "none"}${reference(p.id) ? `, reference ${reference(p.id)}` : ""}`;
  const hovered = active === null ? null : points[active];

  return (
    <figure className="projection">
      <figcaption>{projection.label}</figcaption>
      <div className="plot-area" onPointerLeave={() => setActive(null)}>
        <svg viewBox={`0 0 ${SIZE} ${SIZE}`} width={SIZE} height={SIZE} role="group"
          aria-label={`Display projection of ${points.length} samples; marker shape and colour show the cluster. Points are focusable.`}>
          <rect x="0" y="0" width={SIZE} height={SIZE} fill="#fafafa" />
          {points.map((p, i) => {
            const style = p.label === null ? null : CLUSTER_STYLE[p.label % 2];
            const fill = style?.color ?? "#9c9c9c";
            const ring = active === i ? "#1f2933" : "#fff";
            return (
              <g key={p.id} tabIndex={0} role="img" className="point" aria-label={describe(p)}
                onPointerEnter={() => setActive(i)} onFocus={() => setActive(i)} onBlur={() => setActive(null)}>
                {style?.shape === "square" ? (
                  <rect x={p.cx - 5.5} y={p.cy - 5.5} width={11} height={11} rx={2} fill={fill} stroke={ring} strokeWidth={2} />
                ) : (
                  <circle cx={p.cx} cy={p.cy} r={6} fill={fill} stroke={ring} strokeWidth={2} />
                )}
                <circle cx={p.cx} cy={p.cy} r={12} fill="transparent" className="hit" />
                {reference(p.id) && <text x={p.cx + 8} y={p.cy + 4} fontSize={10} fill="#333">{reference(p.id)}</text>}
              </g>
            );
          })}
        </svg>
        {hovered && (
          <div className="plot-tooltip" role="tooltip" style={{ left: hovered.cx + 14, top: hovered.cy - 10 }}>
            <strong>Cluster {hovered.label ?? "none"}</strong>
            <span>Sample {hovered.id}</span>
            {reference(hovered.id) && <span>Reference {reference(hovered.id)}</span>}
          </div>
        )}
      </div>
      <ul className="legend" aria-label="Legend">
        {CLUSTER_STYLE.map((s, i) => (
          <li key={s.shape}>
            <svg width="12" height="12" aria-hidden="true">
              {s.shape === "square" ? <rect width="10" height="10" x="1" y="1" fill={s.color} /> : <circle cx="6" cy="6" r="5" fill={s.color} />}
            </svg>{" "}
            Cluster {i} ({s.shape})
          </li>
        ))}
      </ul>
      {references && (
        <label className="inline">
          <input type="checkbox" checked={showReference} onChange={(e) => setShowReference(e.target.checked)} />
          Show reference diagnoses (evaluation only; never used for clustering)
        </label>
      )}
      <details>
        <summary>Coordinates as a table</summary>
        <table>
          <thead><tr><th scope="col">Sample</th><th scope="col">x</th><th scope="col">y</th><th scope="col">Cluster</th></tr></thead>
          <tbody>
            {points.map((p) => (
              <tr key={p.id}><td>{p.id}</td><td>{p.x.toFixed(3)}</td><td>{p.y.toFixed(3)}</td><td>{p.label ?? "none"}</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
