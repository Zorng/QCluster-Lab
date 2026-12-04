// Frozen-parameter ZNE diagnostics of a completed QAOA run (#83). The server rebuilds the run's circuit
// from its record, simulates gate noise at scales 1, 3 and 5, and compares unmitigated and extrapolated
// estimates of the expected cost at equal shot budgets. This view shows what it returns; it computes nothing.
import { createContext, useContext, useEffect, useState } from "react";
import { CircleAlert, CircleCheck, Download, Loader } from "lucide-react";
import type { ApiClient, Diagnostic, RunEnvelope, ZneRecord } from "../api/types";
import { MetricChart } from "../components/MetricCharts";
import { NumberField, Section } from "../components/common";
import { Button } from "@/components/ui/button";
import { describeError, formatSeconds, shortId } from "../state/format";

/** What the App provides: starting a diagnostic (and saving it in the browser) and the capability's limits. */
export interface DiagnosticsApi {
  limits: { maxQubits: number; maxRepeats: number; defaultRepeats: number; shotsPerRepeat: number } | null;
  start: (sourceRunId: string, repeats: number) => Promise<{ diagnostic_id: string; comparison_id: string }>;
}
export const DiagnosticsContext = createContext<DiagnosticsApi | null>(null);

const TERMINAL = new Set(["completed", "failed", "lost"]);
const muted = "text-muted-foreground";
const num = (v: number | null | undefined, digits = 4) => (v == null ? "—" : v.toFixed(digits));

/** The ZNE tab of a QAOA run: eligibility, the Run button, progress, then the result. */
export function ZnePanel({ api, run }: { api: ApiClient; run: RunEnvelope }) {
  const diagnostics = useContext(DiagnosticsContext);
  const [repeats, setRepeats] = useState(diagnostics?.limits?.defaultRepeats ?? 30);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [diagnosticId, setDiagnosticId] = useState<string | null>(null);
  const limits = diagnostics?.limits;
  const qubits = run.record.sample_ids.length;
  const reason = !diagnostics || !limits ? "ZNE diagnostics are not available on this server."
    : run.record.status !== "completed" ? `The run is ${run.record.status}; only completed runs can be diagnosed.`
      : qubits > limits.maxQubits ? `This run has ${qubits} samples (qubits); the noisy simulator supports at most ${limits.maxQubits}.`
        : !Number.isInteger(repeats) || repeats < 1 || repeats > limits.maxRepeats ? `Repeats must be from 1 to ${limits.maxRepeats}.` : null;

  const start = async () => {
    if (!diagnostics || reason || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      setDiagnosticId((await diagnostics.start(run.run_id, repeats)).diagnostic_id);
    } catch (e) {
      setError(describeError(e));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-5">
      <Section title="Zero-noise extrapolation" id="zne-title"
        description="Estimates this run's expected cost under simulated gate noise, with and without ZNE. The clustering is not changed.">
        <ul className={`mb-4 space-y-1 text-sm ${muted}`}>
          <li>Same circuit and frozen angles as this run; gate noise only, folded to scales 1, 3 and 5, linear extrapolation.</li>
          <li>Equal shots per repeat for both estimates ({limits ? limits.shotsPerRepeat.toLocaleString("en-US") : "—"}); the exact cost is used only to score them.</li>
        </ul>
        <div className="flex flex-wrap items-end gap-3">
          <NumberField label="Repeats" value={repeats} min={1} onChange={setRepeats} className="max-w-32" />
          <Button className="press" onClick={() => void start()} disabled={!!reason || submitting} aria-describedby={reason ? "zne-blocked" : undefined}>
            {submitting ? "Submitting…" : "Run ZNE diagnostic"}
          </Button>
        </div>
        {reason && <p id="zne-blocked" className="reason mt-2 text-sm text-muted-foreground">{reason}</p>}
        {error && <p role="alert" className="reason mt-2 text-sm text-destructive">Could not start: {error}</p>}
      </Section>
      {diagnosticId && <DiagnosticProgress api={api} diagnosticId={diagnosticId} />}
    </div>
  );
}

/** Polls one diagnostic until it ends, then shows it. */
export function DiagnosticProgress({ api, diagnosticId, pollMs = 800 }: { api: ApiClient; diagnosticId: string; pollMs?: number }) {
  const [diagnostic, setDiagnostic] = useState<Diagnostic | null>(null);
  const [error, setError] = useState<string | null>(null);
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
  }, [api, diagnosticId, pollMs]);
  if (error) return <p role="alert" className="reason text-sm text-destructive">Diagnostic {shortId(diagnosticId)}: {error}</p>;
  if (!diagnostic || !TERMINAL.has(diagnostic.state)) {
    return (
      <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
        <Loader className="size-4 animate-spin motion-reduce:animate-none" aria-hidden="true" />
        Diagnostic {shortId(diagnosticId)}: {diagnostic?.state ?? "submitted"}{diagnostic?.stage ? ` (${diagnostic.stage})` : ""}…
      </p>
    );
  }
  if (!diagnostic.record) return <p role="alert" className="reason text-sm text-destructive">The diagnostic {diagnostic.state} without a record: {diagnostic.error ?? "no reason given"}.</p>;
  return <DiagnosticView record={diagnostic.record} />;
}

export function DiagnosticView({ record }: { record: ZneRecord }) {
  const summary = Object.fromEntries(record.outputs.summary.map((row) => [row.method, row]));
  const check = record.reconstruction_check;
  const stages = record.outputs.circuit_stages;
  const exact = record.outputs.exact_ideal_expectation;
  const discarded = record.outputs.repeats.flatMap((r) => r.samples).filter((s) => s.status === "discarded").length;
  const source = record.configuration.parameter_source;
  const download = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(record, null, 1)], { type: "application/json" }));
    Object.assign(document.createElement("a"), { href: url, download: `${record.diagnostic_id}.json` }).click();
    URL.revokeObjectURL(url);
  };
  return (
    <div className="space-y-5">
      <Section title="ZNE result" id="zne-result-title"
        description={`Diagnostic ${shortId(record.diagnostic_id)} of run ${shortId(record.source_run_id)} · ${record.outputs.repeats.length} repeats`}>
        <p className="mb-3 flex flex-wrap items-center gap-2 text-sm">
          {record.status === "failed" ? <CircleAlert className="size-4 text-destructive" aria-hidden="true" /> : <CircleCheck className="size-4 text-success" aria-hidden="true" />}
          <strong>{record.status === "completed" ? "Completed" : record.status === "partial" ? "Partly completed" : "Failed"}</strong>
          {record.failure_reason && <span className="reason text-destructive">{record.failure_reason}</span>}
        </p>
        <p className={`mb-4 text-sm ${check.passed === false ? "text-destructive" : muted}`}>
          {check.checked
            ? check.passed ? `Rebuilt circuit matches the run's exact cost (difference ${num(check.absolute_difference, 12)}).`
              : `Rebuilt circuit does NOT match the run's exact cost (${num(check.rebuilt_ideal_expectation)} vs ${num(check.source_ideal_expectation)}).`
            : "The source ran with noise, so its saved cost is not an ideal reference; the rebuild was not compared."}
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm" aria-label="Unmitigated versus ZNE">
            <thead><tr className="border-b text-left text-xs uppercase tracking-wide text-muted-foreground">
              <th scope="col" className="px-3 py-2">Estimate</th><th scope="col" className="px-3 py-2">Bias</th><th scope="col" className="px-3 py-2">RMSE</th>
              <th scope="col" className="px-3 py-2">MAE</th><th scope="col" className="px-3 py-2">Variance</th><th scope="col" className="px-3 py-2">Repeats</th><th scope="col" className="px-3 py-2">Shots</th>
            </tr></thead>
            <tbody>
              {(["Unmitigated", "ZNE"] as const).map((method) => {
                const row = summary[method];
                return (
                  <tr key={method} className="border-b last:border-0">
                    <th scope="row" className="px-3 py-2 text-left font-medium">{method}</th>
                    <td className="tabular px-3 py-2">{num(row?.bias)}</td><td className="tabular px-3 py-2">{num(row?.rmse)}</td>
                    <td className="tabular px-3 py-2">{num(row?.mae)}</td><td className="tabular px-3 py-2">{num(row?.variance, 6)}</td>
                    <td className="tabular px-3 py-2">{row ? `${row.paired} paired / ${row.completed + row.incomplete}` : "—"}</td>
                    <td className="tabular px-3 py-2">{row?.shots.toLocaleString("en-US") ?? "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-4 grid gap-3 md:grid-cols-2">
          <MetricChart title="RMSE" note="Error against the exact ideal cost (lower is better)" kind="value"
            bars={(["Unmitigated", "ZNE"] as const).map((m) => ({ key: m, label: m, value: summary[m]?.rmse ?? null }))} />
          <MetricChart title="|Bias|" note="Average signed error, as a size" kind="value"
            bars={(["Unmitigated", "ZNE"] as const).map((m) => ({ key: m, label: m, value: summary[m]?.bias == null ? null : Math.abs(summary[m].bias!) }))} />
        </div>
      </Section>

      <Section title="Noise scales" id="zne-scales-title" description="One simulator execution per row; the exact ideal value scores the estimates only.">
        <div className="overflow-x-auto">
          <table className="w-full text-sm" aria-label="Circuit stages">
            <thead><tr className="border-b text-left text-xs uppercase tracking-wide text-muted-foreground">
              <th scope="col" className="px-3 py-2">Stage</th><th scope="col" className="px-3 py-2">Expected cost</th><th scope="col" className="px-3 py-2">Gates</th>
              <th scope="col" className="px-3 py-2">Noise channels</th><th scope="col" className="px-3 py-2">Status</th>
            </tr></thead>
            <tbody>
              {stages.map((s) => (
                <tr key={`${s.condition}-${s.scale}`} className="border-b last:border-0">
                  <th scope="row" className="px-3 py-2 text-left font-normal">{s.condition === "exact_ideal" ? "Exact ideal (reference)" : `Gate noise × ${s.scale}`}</th>
                  <td className="tabular px-3 py-2">{num(s.expectation)}</td><td className="tabular px-3 py-2">{s.gates ? Object.values(s.gates).reduce((a, b) => a + b, 0) : s.planned_gates}
                    {s.gates && <span className="block text-xs text-muted-foreground">{Object.entries(s.gates).map(([g, n]) => `${g} ${n}`).join(" · ")}</span>}</td>
                  <td className="tabular px-3 py-2">{s.depolarizing_channels ?? "—"}</td>
                  <td className="px-3 py-2">{s.status}{s.reason ? <span className="reason block text-xs text-muted-foreground">{s.reason}</span> : null}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-4">
          <div><dt className={`text-xs ${muted}`}>Simulator executions</dt><dd className="tabular">{record.resources.diagnostic.circuit_executions} ({record.resources.circuit_execution_attempts} attempted)</dd></div>
          <div><dt className={`text-xs ${muted}`}>Sampled shots</dt><dd className="tabular">{record.resources.diagnostic.shots.toLocaleString("en-US")}</dd></div>
          <div><dt className={`text-xs ${muted}`}>Discarded samples</dt><dd className="tabular">{discarded}</dd></div>
          <div><dt className={`text-xs ${muted}`}>Time (simulator)</dt><dd className="tabular">{formatSeconds(record.timing.diagnostic_seconds)}</dd></div>
        </dl>
      </Section>

      <Section title="Provenance" id="zne-provenance-title" actions={
        <Button variant="outline" size="sm" className="press" onClick={download}><Download className="size-4" aria-hidden="true" />{record.diagnostic_id}.json</Button>}>
        <dl className="grid gap-x-4 gap-y-1 text-sm sm:grid-cols-[auto_1fr]">
          <dt className={muted}>Source</dt><dd>{source.kind === "browser_bundle" ? "Copy saved in this browser" : "Server record"} · run <code className="font-mono text-xs">{record.source_run_id}</code></dd>
          <dt className={muted}>Exact ideal cost</dt><dd className="tabular">{num(exact, 6)} (evaluation only)</dd>
          <dt className={muted}>Frozen angles</dt><dd className="tabular">{record.configuration.frozen_parameters.map((v) => v.toFixed(6)).join(", ")}</dd>
          <dt className={muted}>Seeds</dt><dd className="tabular">{record.configuration.seeds[0]}–{record.configuration.seeds[record.configuration.seeds.length - 1]} ({record.configuration.seeds.length})</dd>
          <dt className={muted}>Extrapolation</dt><dd className="tabular">{record.configuration.fit}, weights {record.configuration.intercept_weights.map((w) => w.toFixed(4)).join(", ")}</dd>
        </dl>
      </Section>
    </div>
  );
}
