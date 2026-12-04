import { useState } from "react";
import { Download } from "lucide-react";
import type { ApiClient, ZneRecord, ZneSample } from "../api/types";
import { MetricChart } from "../components/MetricCharts";
import { Section } from "../components/common";
import { Button } from "../components/ui/button";
import { describeError, formatSeconds, shortId } from "../state/format";

const METHODS = ["Unmitigated", "ZNE"] as const;
const muted = "text-muted-foreground";
const th = "px-3 py-2 text-left text-xs font-medium text-muted-foreground";
const td = "px-3 py-2 align-top";
const num = (v: number | null | undefined, digits = 4) => v == null ? "—" : v.toFixed(digits);
const count = (n: number) => n.toLocaleString("en-US");

export function DiagnosticView({ record, mode, onOpenSource, exportBundle }: {
  record: ZneRecord;
  mode: ApiClient["mode"];
  onOpenSource?: () => void;
  exportBundle?: () => Promise<void>;
}) {
  const [exportError, setExportError] = useState<string | null>(null);
  const { configuration, reconstruction_check: check, outputs, resources } = record;
  const exact = outputs.exact_ideal_expectation;
  const summary = Object.fromEntries(outputs.summary.map((row) => [row.method, row]));
  const usableReference = exact != null && check.passed !== false;
  const paired = outputs.repeats.filter((r) => usableReference && r.unmitigated !== null && r.zne !== null);
  const rmse = summary.ZNE?.rmse;
  const baselineRmse = summary.Unmitigated?.rmse;
  const change = paired.length > 0 && rmse != null && baselineRmse != null ? rmse - baselineRmse : null;
  const status = { completed: "Completed", partial: "Partly completed", failed: "Failed" }[record.status];

  const download = async () => {
    setExportError(null);
    try {
      await exportBundle?.();
    } catch (e) {
      setExportError(describeError(e));
    }
  };

  return (
    <div className="space-y-5">
      <Section title="ZNE result" id="zne-result-title" description={`${mode === "fixture" ? "Fixture replay" : "Live simulator diagnostic"} · ${shortId(record.diagnostic_id)}`}
        actions={exportBundle && <Button variant="outline" size="sm" onClick={() => void download()}>
          <Download className="size-4" aria-hidden="true" />Export ZNE bundle
        </Button>}>
        {exportError && <p role="alert" className="reason text-sm text-destructive">{exportError}</p>}
        <p className="mb-3 flex flex-wrap items-center gap-2 text-sm">
          <strong className={record.status === "failed" ? "text-destructive" : record.status === "partial" ? "text-warning" : "text-success"}>{status}</strong>
          {record.failure_reason && <span className="reason">{record.failure_reason}</span>}
        </p>
        <p className="mb-3 text-sm">This diagnostic estimates expected cost at frozen angles. Clustering scores belong to the source run.</p>
        <p className="mb-4 rounded-md border bg-muted/30 p-3 text-sm">
          <strong>Exact ideal simulator reference</strong> <span className="ml-1 tabular font-semibold">{num(exact, 6)}</span>
          <span className={`ml-2 ${muted}`}>{exact == null ? "Unavailable" : "Evaluation reference only. No shots."}</span>
        </p>
        <p className={`mb-3 text-sm ${muted}`}>
          Both estimates have the same planned shot budget. This table compares only repeats where both estimates
          and the ideal reference are available.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-sm" aria-label="Unmitigated versus ZNE">
            <thead><tr className="border-b">
              {["Estimate", "Mean cost", "Signed bias", "Sample variance", "RMSE", "MAE", "Paired / completed / planned repeats", "Shots used"]
                .map((label) => <th key={label} scope="col" className={th}>{label}</th>)}
            </tr></thead>
            <tbody>
              {METHODS.map((method) => {
                const row = summary[method];
                const mean = paired.length ? paired.reduce((sum, r) => sum + (method === "ZNE" ? r.zne! : r.unmitigated!), 0) / paired.length : null;
                return (
                  <tr key={method} className="border-b last:border-0">
                    <th scope="row" className={`text-left font-medium ${td}`}>{method}</th>
                    <td className={`tabular ${td}`}>{num(mean)}</td>
                    <td className={`tabular ${td}`}>{num(usableReference ? row?.bias : null)}</td>
                    <td className={`tabular ${td}`}>{num(usableReference ? row?.variance : null, 6)}</td>
                    <td className={`tabular ${td}`}>{num(usableReference ? row?.rmse : null)}</td>
                    <td className={`tabular ${td}`}>{num(usableReference ? row?.mae : null)}</td>
                    <td className={`tabular ${td}`}>{row ? `${usableReference ? row.paired : "—"} / ${row.completed} / ${row.completed + row.incomplete}` : "—"}</td>
                    <td className={`tabular ${td}`}>{row ? count(row.shots) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className={`mt-3 text-xs ${muted}`}>
          Signed bias is the mean estimate minus the ideal reference. Sample variance measures spread across paired
          repeats using n − 1 and requires at least two pairs. RMSE is the root mean square error against the reference.
          Shots used include unsuccessful or discarded repeats where shots were sampled.
        </p>
        {check.passed === false ? <p className="mt-3 text-sm text-warning">The reconstruction check failed. The recorded values below are available for troubleshooting.</p>
          : paired.length === 0 && <p className="mt-3 text-sm text-warning">No paired estimates are available for the error comparison. See the available repeat results below.</p>}
        {paired.length === 1 && <p className="mt-3 text-sm">One paired repeat. Across-repeat variance is unavailable.</p>}
        {change != null && (
          <p className="mt-3 text-sm font-medium">
            {change === 0 ? "ZNE and the unmitigated baseline have equal RMSE."
              : `ZNE RMSE is ${Math.abs(change).toPrecision(3)} ${change > 0 ? "higher" : "lower"} than the unmitigated baseline.`}
          </p>
        )}
        {paired.length > 0 && <div className="mt-4 grid gap-3 md:grid-cols-2">
          <MetricChart title="RMSE" note="Error against the ideal reference (lower is better)" kind="value"
            bars={METHODS.map((method) => ({ key: method, label: method, value: summary[method]?.rmse ?? null }))} />
          <MetricChart title="|Bias|" note="Magnitude of the average signed error" kind="value"
            bars={METHODS.map((method) => ({ key: method, label: method, value: summary[method]?.bias == null ? null : Math.abs(summary[method].bias) }))} />
        </div>}
      </Section>

      <Section title="Sampled cost by repeat" id="zne-repeat-title"
        description="Each row uses a separate measurement seed. The folded scale 1 sample is separate from the full-budget unmitigated baseline. The scale 0 estimate comes from extrapolation.">
        <div className="overflow-x-auto">
          <table className="w-full text-sm" aria-label="Sampled costs by repeat">
            <thead><tr className="border-b">
              {["Seed", "Unmitigated × 1", ...configuration.scales.map((scale) => `ZNE input × ${scale}`), "ZNE estimate (scale 0)"]
                .map((label) => <th key={label} scope="col" className={th}>{label}</th>)}
            </tr></thead>
            <tbody>
              {outputs.repeats.map((repeat) => (
                <tr key={repeat.seed} className="border-b last:border-0">
                  <th scope="row" className={`tabular text-left font-medium ${td}`}>{repeat.seed}</th>
                  <SampleCell sample={repeat.samples.find((s) => s.method === "Unmitigated")} />
                  {configuration.scales.map((scale) => <SampleCell key={scale}
                    sample={repeat.samples.find((s) => s.method === "ZNE" && s.scale === scale)} />)}
                  <td className={`tabular ${td}`}>{num(repeat.zne)}
                    {repeat.zne_reason && <span className="reason block text-xs text-warning">{repeat.zne_reason}</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>

      <Section title="Simulator work" id="zne-scales-title"
        description="The simulator computes one probability distribution for each circuit stage. These expectations are separate from the estimated costs from shots above.">
        <div className="overflow-x-auto">
          <table className="w-full text-sm" aria-label="Circuit stages">
            <thead><tr className="border-b">
              {["Stage", "Simulator expectation", "Recorded / planned gates", "Noise channels", "Executions / attempts", "Status"]
                .map((label) => <th key={label} scope="col" className={th}>{label}</th>)}
            </tr></thead>
            <tbody>
              {outputs.circuit_stages.map((s) => (
                <tr key={`${s.condition}-${s.scale}`} className="border-b last:border-0">
                  <th scope="row" className={`text-left font-medium ${td}`}>{s.condition === "exact_ideal" ? "Exact ideal (reference)" : `Gate noise × ${s.scale}`}</th>
                  <td className={`tabular ${td}`}>{num(s.expectation)}</td>
                  <td className={`tabular ${td}`}>{s.gates ? count(Object.values(s.gates).reduce((a, b) => a + b, 0)) : "—"} / {count(s.planned_gates)}
                    {s.gates && <span className={`block text-xs ${muted}`}>{Object.entries(s.gates).map(([g, n]) => `${g} ${n}`).join(" · ")}</span>}
                  </td>
                  <td className={`tabular ${td}`}>{s.depolarizing_channels ?? "—"}</td>
                  <td className={`tabular ${td}`}>{s.circuit_executions} / {s.circuit_execution_attempts}</td>
                  <td className={td}>{s.status}{s.reason && <span className={`reason block text-xs ${muted}`}>{s.reason}</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <dl className="mt-4 grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
          <div><dt className={`text-xs ${muted}`}>Simulator executions</dt><dd className="tabular">{resources.diagnostic.circuit_executions} ({resources.circuit_execution_attempts} attempted)</dd></div>
          <div><dt className={`text-xs ${muted}`}>Sampled shots</dt><dd className="tabular">{count(resources.diagnostic.shots)}</dd></div>
          <div><dt className={`text-xs ${muted}`}>Time (simulator)</dt><dd className="tabular">{formatSeconds(record.timing.diagnostic_seconds)}</dd></div>
        </dl>
      </Section>

      <Section title="Provenance" id="zne-provenance-title">
        <dl className="grid gap-x-4 gap-y-2 text-sm sm:grid-cols-[auto_1fr]">
          <dt className={muted}>Source run</dt><dd>{onOpenSource
            ? <Button variant="link" className="h-auto break-all p-0 text-left font-mono text-xs" onClick={onOpenSource}>{record.source_run_id}</Button>
            : <code className="break-all text-xs">{record.source_run_id}</code>}
            {" · "}{configuration.parameter_source.kind === "browser_bundle" ? "Browser-saved source" : "Server source"}</dd>
          <dt className={muted}>Frozen angles</dt><dd className="tabular">{configuration.frozen_parameters.map((v, i) =>
            `${configuration.parameter_names[i] ?? i + 1} = ${v}`).join(" · ")}</dd>
          <dt className={muted}>Readout noise</dt><dd>Off</dd>
          <dt className={muted}>Extrapolation</dt><dd>Unweighted linear fit to scale 0</dd>
        </dl>
        <p className={`mt-3 text-sm ${check.passed === false ? "text-destructive" : muted}`}>
          {check.checked
            ? check.passed ? `Rebuilt circuit matches the source run’s exact ideal cost (difference ${num(check.absolute_difference, 12)}).`
              : `Rebuilt circuit differs from the source run’s exact ideal cost (${num(check.rebuilt_ideal_expectation)} vs ${num(check.source_ideal_expectation)}).`
            : "The source did not provide a usable exact ideal reference for the reconstruction check."}
        </p>
      </Section>
    </div>
  );
}

function SampleCell({ sample }: { sample?: ZneSample }) {
  return (
    <td className={`tabular ${td}`}>{num(sample?.estimate)}
      {sample && <>
        <span className={`block text-xs ${muted}`}>{count(sample.shots)} / {count(sample.planned_shots)} shots</span>
        {sample.status !== "completed" && <span className="reason block text-xs text-warning">
          {sample.status}{sample.reason ? ` · ${sample.reason}` : ""}
        </span>}
      </>}
    </td>
  );
}

