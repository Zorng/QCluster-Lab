// Small-multiple bar charts comparing runs on one measure each (Silhouette, ARI, time, shots). One axis per
// chart, never two scales on one. Scores use a fixed −1…1 axis with zero marked, so a weak score never
// looks strong; counts and times start at zero. Unavailable values say why instead of drawing a bar.
// The comparison table under the charts is the exact view.
import { useState } from "react";
import { cn } from "@/lib/utils";

export interface Bar {
  key: string;
  label: string;
  /** Second line under the label (optimizer, noise, representation…). */
  sublabel?: string;
  value: number | null;
  reason?: string | null;
  /** Series for grouped charts (e.g. classical / quantum); colour from SERIES. */
  series?: number;
}

/** Two validated series colours (the app's cluster pair), always with a legend and labels. */
export const SERIES = ["var(--cluster-0)", "var(--cluster-1)"] as const;

type Kind = "score" | "seconds" | "count" | "value";

function format(value: number, kind: Kind): string {
  if (kind === "score" || kind === "value") return value.toFixed(kind === "value" ? 4 : 3);
  if (kind === "count") return Math.round(value).toLocaleString("en-US");
  return value < 1 ? `${(value * 1000).toFixed(0)} ms` : `${value.toFixed(value < 10 ? 2 : 1)} s`;
}

export function MetricChart({ title, note, kind, bars }: { title: string; note?: string; kind: Kind; bars: Bar[] }) {
  const [active, setActive] = useState<string | null>(null);
  const values = bars.map((b) => b.value).filter((v): v is number => v !== null);
  const [lo, hi] = kind === "score" ? [-1, 1] : [0, Math.max(...values, 0) || 1];
  const span = hi - lo;
  const zero = ((0 - lo) / span) * 100;
  return (
    <figure className="min-w-0 rounded-lg border p-3">
      <figcaption className="mb-2">
        <span className="text-sm font-medium">{title}</span>
        {note && <span className="block text-xs text-muted-foreground">{note}</span>}
      </figcaption>
      <ul className="space-y-1.5">
        {bars.map((bar) => {
          const v = bar.value;
          // Every bar starts at zero: to the right for positive values, to the left for negative scores.
          const left = v === null ? zero : ((Math.min(0, v) - lo) / span) * 100;
          const width = v === null ? 0 : (Math.abs(v) / span) * 100;
          const shown = v === null ? `unavailable${bar.reason ? `: ${bar.reason}` : ""}` : format(v, kind);
          const negative = v !== null && v < 0;
          return (
            <li key={bar.key} className="grid grid-cols-[minmax(6rem,9rem)_1fr_auto] items-center gap-2 text-xs"
              onMouseEnter={() => setActive(bar.key)} onMouseLeave={() => setActive(null)}>
              <span className="min-w-0 leading-tight">
                <span className="block truncate text-foreground" title={bar.label}>{bar.label}</span>
                {bar.sublabel && <span className="block truncate text-muted-foreground" title={bar.sublabel}>{bar.sublabel}</span>}
              </span>
              <span tabIndex={0} role="img" aria-label={`${title}, ${bar.label}${bar.sublabel ? ` (${bar.sublabel})` : ""}: ${shown}`}
                onFocus={() => setActive(bar.key)} onBlur={() => setActive(null)}
                className="relative block h-4 rounded outline-none focus-visible:ring-2 focus-visible:ring-ring">
                {kind === "score" && <span className="absolute inset-y-[-2px] w-px bg-border" style={{ left: `${zero}%` }} aria-hidden="true" />}
                {v !== null && (
                  <span className={cn("absolute top-1/2 h-2.5 -translate-y-1/2", negative ? "rounded-l" : "rounded-r")}
                    style={{ left: `${left}%`, width: `max(${width}%, 2px)`, background: SERIES[bar.series ?? 0] ?? SERIES[0] }} />
                )}
                {active === bar.key && (
                  <span role="tooltip" className="pointer-events-none absolute -top-8 left-1/2 z-10 -translate-x-1/2 whitespace-nowrap rounded-md border bg-popover px-2 py-1 text-popover-foreground shadow-md">
                    {bar.label}{bar.sublabel ? ` · ${bar.sublabel}` : ""}: <strong className="tabular">{shown}</strong>
                  </span>
                )}
              </span>
              <span className={cn("tabular text-right", v === null && "italic text-muted-foreground")}>{v === null ? "n/a" : format(v, kind)}</span>
            </li>
          );
        })}
      </ul>
      {kind === "score" && (
        <div className="mt-1 grid grid-cols-[minmax(6rem,9rem)_1fr_auto] gap-2 text-[10px] text-muted-foreground" aria-hidden="true">
          <span /><span className="flex justify-between"><span>−1</span><span>0</span><span>1</span></span><span className="invisible">0.000</span>
        </div>
      )}
    </figure>
  );
}

export function SeriesLegend({ names }: { names: string[] }) {
  return (
    <ul className="flex flex-wrap gap-4 text-xs text-muted-foreground" aria-label="Legend">
      {names.map((name, i) => (
        <li key={name} className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-sm" style={{ background: SERIES[i] }} aria-hidden="true" />{name}
        </li>
      ))}
    </ul>
  );
}
