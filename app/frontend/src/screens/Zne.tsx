import { createContext, useContext, useEffect, useId, useState, type ReactNode } from "react";
import { Loader } from "lucide-react";
import type { ApiClient, Diagnostic, RunEnvelope, ZneLimits } from "../api/types";
import { NumberField, Section } from "../components/common";
import { Button } from "../components/ui/button";
import { describeError, humanReason, shortId } from "../state/format";
import { DiagnosticView } from "./ZneResult";

interface DiagnosticSubmission {
  diagnostic_id: string;
  comparison_id: string;
}

export interface DiagnosticsApi {
  limits: ZneLimits | null;
  gateNoiseDescription?: string;
  start: (sourceRunId: string, repeats: number) => Promise<DiagnosticSubmission>;
  renderResult: (submission: DiagnosticSubmission) => ReactNode;
  openSource: (sourceRunId: string, comparisonId: string) => void;
}

export const DiagnosticsContext = createContext<DiagnosticsApi | null>(null);

const TERMINAL = new Set(["completed", "failed", "lost"]);
const count = (n: number) => n.toLocaleString("en-US");

function foldedGateCounts(run: RunEnvelope, scales: number[]) {
  const resources = run.record.outputs.qaoa?.circuit?.resources;
  const oneQubit = resources?.single_qubit_gates;
  const twoQubit = resources?.two_qubit_gates;
  if (oneQubit == null || twoQubit == null) return null;
  // #83 uses the executed basis, where each logical ZZ becomes CNOT, RZ, CNOT.
  return scales.map((scale) => ({ scale, gates: scale * (oneQubit + 3 * twoQubit) }));
}

export function zneSourceBlocker(run: RunEnvelope, limits: ZneLimits | null | undefined): string | null {
  if (!limits) return "ZNE diagnostics are not available on this server.";
  const { record } = run;
  if (run.method !== "qaoa") return "ZNE needs a QAOA source run.";
  if (run.state !== "completed" || record.status !== "completed") return "Only completed QAOA runs can be diagnosed.";
  const qubits = record.sample_ids.length;
  if (qubits > limits.n_samples.max) {
    return `This run has ${qubits} samples (qubits); the noisy simulator supports at most ${limits.n_samples.max}.`;
  }
  const { qaoa } = record.outputs;
  const config = record.configuration.qaoa as { p?: number; penalty?: number } | undefined;
  const depth = config?.p;
  if (typeof depth !== "number" || !Number.isInteger(depth) || depth < 1 ||
    typeof config?.penalty !== "number" || !Number.isFinite(config.penalty) || config.penalty < 0) {
    return "The source run is missing its QAOA depth or balance penalty.";
  }
  const angles = qaoa?.parameters;
  if (!angles || angles.length !== 2 * depth || !angles.every(Number.isFinite)) {
    return "The source run is missing the final QAOA angles.";
  }
  const graph = record.outputs.graph as { sample_ids?: string[]; weights?: number[][] } | undefined;
  if (!graph?.weights?.length || graph.sample_ids?.length !== qubits ||
    !record.sample_ids.every((id, index) => id === graph.sample_ids?.[index]) ||
    record.dataset.selection?.labels_used !== false) {
    return "The source run is missing a saved graph or matching label-free sample IDs.";
  }
  const oversized = foldedGateCounts(run, limits.scales)?.filter((row) => row.gates > limits.max_gates_per_circuit).at(-1);
  return oversized
    ? `Scale ${oversized.scale} needs ${count(oversized.gates)} gates, above the simulator limit of ${count(limits.max_gates_per_circuit)}.`
    : null;
}

export function ZnePanel({ mode, run }: { mode: ApiClient["mode"]; run: RunEnvelope }) {
  const diagnostics = useContext(DiagnosticsContext);
  const limits = diagnostics?.limits;
  const [requestedRepeats, setRepeats] = useState<number>();
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submission, setSubmission] = useState<DiagnosticSubmission | null>(null);
  const repeats = requestedRepeats ?? limits?.repeats.default ?? 1;
  const validRepeats = !!limits && Number.isInteger(repeats) && repeats >= limits.repeats.min && repeats <= limits.repeats.max;
  const blocker = zneSourceBlocker(run, limits) ??
    (limits && !validRepeats ? `Repeats must be from ${limits.repeats.min} to ${limits.repeats.max}.` : null);
  const reasonId = useId();
  const planId = useId();
  const gates = limits && foldedGateCounts(run, limits.scales);
  const output = run.record.outputs.qaoa;

  const start = async () => {
    if (!diagnostics || blocker || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      setSubmission(await diagnostics.start(run.run_id, repeats));
    } catch (e) {
      setError(describeError(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-5">
      <Section title="Zero-noise extrapolation" id="zne-title"
        description="Estimate the expected QAOA cost at the source run’s frozen angles. The diagnostic leaves its cluster assignments, Silhouette and ARI unchanged.">
        <p className="mb-3 text-sm font-medium">
          {mode === "fixture"
            ? "Fixture replay · shows a previously computed diagnostic. No new simulation runs."
            : "Live diagnostic · runs a new simulation. Notebook results are listed separately under Saved studies."}
        </p>
        <dl className="grid gap-x-6 gap-y-3 text-sm sm:grid-cols-2" id={planId}>
          <div><dt className="text-muted-foreground">Source run</dt><dd className="break-all font-mono text-xs">{run.run_id}</dd></div>
          <div><dt className="text-muted-foreground">Frozen angles</dt><dd className="tabular break-words">
            {output?.parameters?.map((angle, index) => `${output.circuit?.parameter_names?.[index] ?? `Angle ${index + 1}`} = ${angle}`).join(" · ") || "Unavailable"}
          </dd></div>
          <div><dt className="text-muted-foreground">Noise model</dt><dd>Synthetic gate depolarization. Readout noise is off.</dd>
            {diagnostics?.gateNoiseDescription && <dd className="text-xs text-muted-foreground">{diagnostics.gateNoiseDescription}</dd>}
          </div>
          {limits && <>
            <div><dt className="text-muted-foreground">Folding scales</dt><dd>
              {limits.scales.join(", ")} · first-order extrapolation to scale 0
            </dd>
              {gates && <dd className="text-xs text-muted-foreground">{gates.map((row) => `×${row.scale}: ${count(row.gates)} gates`).join(" · ")}</dd>}
            </div>
            <div><dt className="text-muted-foreground">Shot budget</dt><dd>
              {count(limits.total_shots_per_repeat)} per repeat for each estimate.
              {" "}Baseline uses scale 1 and ZNE uses {count(limits.total_shots_per_repeat / limits.scales.length)} shots at each scale.
            </dd>
              {validRepeats && <dd className="font-medium">{count(2 * repeats * limits.total_shots_per_repeat)} shots planned in total</dd>}
            </div>
            <div><dt className="text-muted-foreground">Planned simulator executions</dt><dd>
              {limits.scales.length + 1} · one exact ideal reference plus one per noisy scale. Repeats sample the resulting distributions.
            </dd></div>
          </>}
        </dl>
        <div className="mt-4 flex flex-wrap items-end gap-3">
          <NumberField label="Repeats" value={repeats} min={limits?.repeats.min ?? 1} onChange={setRepeats} className="max-w-32" />
          <Button className="press" onClick={() => void start()} disabled={!!blocker || submitting}
            aria-describedby={blocker ? `${planId} ${reasonId}` : planId}>
            {submitting ? "Submitting…" : mode === "fixture" ? "Replay ZNE diagnostic" : "Run ZNE diagnostic"}
          </Button>
        </div>
        {blocker && <p id={reasonId} className="reason mt-2 text-sm text-muted-foreground">{blocker}</p>}
        {error && <p role="alert" className="reason mt-2 text-sm text-destructive">Could not start the diagnostic: {error}</p>}
      </Section>
      {submission && diagnostics?.renderResult(submission)}
    </div>
  );
}

export function DiagnosticProgress({ api, diagnosticId, pollMs = 800, exportBundle }: {
  api: ApiClient; diagnosticId: string; pollMs?: number; exportBundle?: () => Promise<void>;
}) {
  const diagnostics = useContext(DiagnosticsContext);
  const [diagnostic, setDiagnostic] = useState<Diagnostic | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const next = await api.getDiagnostic(diagnosticId);
        if (cancelled) return;
        setDiagnostic(next);
        setError(null);
        if (!TERMINAL.has(next.state)) timer = setTimeout(tick, pollMs);
      } catch (e) {
        if (!cancelled) setError(describeError(e));
      }
    };
    void tick();
    return () => { cancelled = true; clearTimeout(timer); };
  }, [api, diagnosticId, pollMs, retry]);

  if (diagnostic?.record && TERMINAL.has(diagnostic.state)) {
    const comparisonId = diagnostic.comparison_id;
    return <DiagnosticView record={diagnostic.record} mode={api.mode} exportBundle={exportBundle}
      onOpenSource={diagnostics && comparisonId ? () => diagnostics.openSource(diagnostic.source_run_id, comparisonId) : undefined} />;
  }
  if (error) return (
    <div className="space-y-2">
      <p role="alert" className="reason text-sm text-destructive">Could not read diagnostic {shortId(diagnosticId)}: {error}</p>
      <Button variant="outline" size="sm" onClick={() => { setError(null); setRetry((n) => n + 1); }}>Retry status check</Button>
    </div>
  );
  if (diagnostic && TERMINAL.has(diagnostic.state)) {
    return <p role="alert" className="reason text-sm text-destructive">
      The diagnostic {diagnostic.state} without a record: {diagnostic.error ?? "no reason given"}.
    </p>;
  }
  return (
    <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
      <Loader className="size-4 animate-spin motion-reduce:animate-none" aria-hidden="true" />
      {diagnostic ? `Diagnostic ${shortId(diagnosticId)}: ${diagnostic.state}${diagnostic.stage ? ` · ${humanReason(diagnostic.stage)}` : ""}`
        : `Checking diagnostic ${shortId(diagnosticId)}…`}
    </p>
  );
}
