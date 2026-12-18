// Compact header indicators (Live / Fixture, Simulation) that expand into their explanation, in place
// of the full-width banners. A button with aria-expanded and a small panel; Escape or a click outside
// closes it.
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Cpu, Database, Info, Server } from "lucide-react";
import { cn } from "@/lib/utils";

function Indicator({ label, icon, tone, children }: { label: string; icon: ReactNode; tone: string; children: ReactNode }) {
  const [open, setOpen] = useState(false);
  const panel = useId();
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (event: Event) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !ref.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("keydown", close);
    document.addEventListener("pointerdown", close);
    return () => { document.removeEventListener("keydown", close); document.removeEventListener("pointerdown", close); };
  }, [open]);
  return (
    <div ref={ref} className="relative">
      <button type="button" aria-expanded={open} aria-controls={panel} onClick={() => setOpen((v) => !v)}
        className={cn("inline-flex h-7 items-center gap-1 rounded-md px-2 text-xs font-medium hover:bg-muted", tone)}>
        {icon}{label}<Info className={cn("size-3.5 opacity-60 transition-opacity", open && "opacity-100")} aria-hidden="true" />
      </button>
      {open && (
        <div id={panel} role="note" className="absolute right-0 top-9 z-40 w-[min(22rem,calc(100vw-2rem))] rounded-lg border bg-popover p-3 text-sm text-popover-foreground shadow-md">
          {children}
        </div>
      )}
    </div>
  );
}

export function ModeIndicator({ mode }: { mode: "fixture" | "live" }) {
  return mode === "live" ? (
    <Indicator label="Live" tone="text-success" icon={<Server className="size-3.5" aria-hidden="true" />}>
      <p><strong>Runs execute on the backend.</strong> Each run goes through the Python package on the server and is
        saved there as a run record you can download.</p>
    </Indicator>
  ) : (
    <Indicator label="Fixture" tone="text-warning" icon={<Database className="size-3.5" aria-hidden="true" />}>
      <p><strong>Nothing is executed.</strong> Submissions are checked and serialized, then saved example records from
        the real pipeline are replayed (WDBC subsets, ideal and noisy simulation). Each results page shows the settings
        the record was really produced with.</p>
    </Indicator>
  );
}

export function SimulationIndicator() {
  return (
    <Indicator label="Simulation" tone="text-muted-foreground" icon={<Cpu className="size-3.5" aria-hidden="true" />}>
      <p><strong>No quantum hardware.</strong> QAOA circuits and quantum-assisted PCA run on a simulator, ideal or with the
        declared noise model. Times are simulator times, not hardware times.</p>
    </Indicator>
  );
}
