// #78: one classical-versus-quantum-assisted PCA submission. First the two representations (fitted once
// each, on the same population), then the clustering on each, grouped by method. Nothing is averaged,
// method-specific objective costs are not shown as scores, and a missing branch stays missing.
import type { ReactNode } from "react";
import type { RepresentationComparison, RepresentationFit, RunEnvelope } from "../api/types";
import { CounterValue, MetricValue, Section, StatusBadge } from "../components/common";
import { conditionOf } from "../api/fixtureClient";
import { RunCharts } from "./ResultsScreen";
import { clusterLabel, clusterNames } from "../state/clusters";
import { METHOD_LABELS, formatSeconds, shortId } from "../state/format";
import { NOISE_LABELS, OPTIMIZER_LABELS } from "../state/form";

const BRANCHES = [["classical", "Classical PCA"], ["quantum", "Quantum-assisted PCA"]] as const;
type Branch = (typeof BRANCHES)[number][0];
const th = "px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-muted-foreground";
const td = "px-3 py-2 align-top tabular";

export const branchOf = (run: RunEnvelope): Branch | null => {
  const branch = run.representation_fit?.branch;
  return branch === "classical" || branch === "quantum" ? branch : null;
};

/** Method plus what makes two runs of the same method different (optimizer, noise): the row key. */
function variantOf(run: RunEnvelope): string {
  const parts = [METHOD_LABELS[run.method] ?? run.method];
  const optimizer = run.record.configuration.optimizer?.method;
  if (run.method === "qaoa" && optimizer) parts.push(OPTIMIZER_LABELS[optimizer] ?? optimizer);
  const condition = run.method === "qaoa" ? conditionOf(run) : null;
  if (condition && condition !== "ideal") parts.push(NOISE_LABELS[condition]);
  return parts.join(" · ");
}

const pct = (value: number | null | undefined) => (value == null ? "—" : `${(100 * value).toFixed(1)}%`);
const degrees = (radians: number) => `${(radians * 180 / Math.PI).toFixed(1)}°`;

/** The representation table's cells for one fit. */
function fitCells(fit: RepresentationFit): Record<string, ReactNode> {
  const r = fit.resources;
  const rejected = r?.tomography_shots != null && r?.tomography_accepted_shots != null ? r.tomography_shots - r.tomography_accepted_shots : null;
  return {
    status: fit.available ? <span>{fit.status}{fit.reason ? <span className="reason block text-xs text-muted-foreground">{fit.reason}</span> : null}</span>
      : <span className="reason text-muted-foreground">{fit.reason ?? "no fit"}</span>,
    variance: pct(fit.captured_variance),
    seconds: fit.timing?.charged_fit_seconds != null ? formatSeconds(fit.timing.charged_fit_seconds) : "—",
    discovery: <CounterValue value={r?.discovery_shots} emptyText="—" />,
    tomography: <CounterValue value={r?.tomography_shots} emptyText="—" />,
    rejected: <CounterValue value={rejected} emptyText="—" />,
    id: fit.representation_id ? <code className="font-mono text-xs">{shortId(fit.representation_id)}</code> : "—",
  };
}

export function PairedComparison({ runs, comparison, onOpen }: {
  runs: RunEnvelope[]; comparison: RepresentationComparison; onOpen: (ids: string[]) => void;
}) {
  const fits = { classical: comparison.branches.classical, quantum: comparison.branches.quantum };
  const columns = { classical: fitCells(fits.classical), quantum: fitCells(fits.quantum) };
  const fitRows: [string, string][] = [
    ["status", "Fit status"], ["variance", "Captured variance (of the scaled population)"],
    ["seconds", "Fit time, charged once (simulated for the measured fit)"], ["discovery", "Discovery shots"],
    ["tomography", "Tomography shots (incl. rejected)"], ["rejected", "of which rejected"], ["id", "Fit ID (reused by every run of the branch)"],
  ];
  const variants = [...new Set(runs.map(variantOf))];
  const cell = (variant: string, branch: Branch) => runs.find((r) => variantOf(r) === variant && branchOf(r) === branch);
  const missing = (branch: Branch) => fits[branch].available && fits[branch].status === "completed"
    ? "no saved record for this run" : `no result: the ${branch === "quantum" ? "quantum-assisted" : "classical"} fit did not complete`;
  const a = comparison.agreement;
  const population = comparison.population;

  return (
    <>
      <Section title="Representation comparison" id="representation-comparison-title"
        description={`Both fitted once on the same ${population.n_samples ?? "?"} × ${population.n_features} z-scored samples, ${a?.components ?? fits.classical.components ?? "?"} dimensions.`}>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="border-b"><th scope="col" className={th}>Measure</th>
              {BRANCHES.map(([b, label]) => <th key={b} scope="col" className={th}>{label}</th>)}</tr></thead>
            <tbody>
              {fitRows.map(([key, label]) => (
                <tr key={key} className="border-b last:border-0">
                  <th scope="row" className="px-3 py-2 text-left font-normal text-muted-foreground">{label}</th>
                  {BRANCHES.map(([b]) => <td key={b} className={td}>{columns[b][key]}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 rounded-lg bg-muted/50 p-3 text-sm" aria-label="Subspace agreement">
          {a ? (
            <dl className="grid gap-2 sm:grid-cols-3">
              <div><dt className="text-xs text-muted-foreground">Subspace agreement (mean cos², 1 = same subspace)</dt><dd className="tabular font-medium">{a.subspace_agreement.toFixed(3)}</dd></div>
              <div><dt className="text-xs text-muted-foreground">Principal angles</dt><dd className="tabular font-medium">{a.principal_angles_radians.map(degrees).join(", ")}</dd></div>
              <div><dt className="text-xs text-muted-foreground">Projector distance ‖P_c − P_q‖</dt><dd className="tabular font-medium">{a.projector_distance.toFixed(3)}</dd></div>
            </dl>
          ) : <p role="status" className="reason text-muted-foreground">No agreement measured: {comparison.reason}.</p>}
          <p className="mt-2 text-muted-foreground">Compares the two subspaces, not individual axes, so axis order and sign do not matter. Measured time is simulator time.</p>
        </div>
      </Section>

      <RunCharts runs={[...runs].sort((x, y) => variantOf(x).localeCompare(variantOf(y)) || (branchOf(x) === "classical" ? -1 : 1))}
        series={(run) => (branchOf(run) === "quantum" ? 1 : 0)} legend={["Classical PCA", "Quantum-assisted PCA"]} />

      <Section title="Clustering on each representation" id="paired-runs-title"
        description="Same samples, seeds and settings on both: only the representation differs.">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead><tr className="border-b">
              <th scope="col" className={th}>Method</th><th scope="col" className={th}>Representation</th>
              <th scope="col" className={th}>Status</th><th scope="col" className={th}>Silhouette</th><th scope="col" className={th}>ARI</th>
              <th scope="col" className={th}>Cluster sizes</th><th scope="col" className={th}>Solver time</th><th scope="col" className={th}><span className="sr-only">Run</span></th>
            </tr></thead>
            <tbody>
              {variants.flatMap((variant) => BRANCHES.map(([b, label], i) => {
                const run = cell(variant, b);
                return (
                  <tr key={`${variant}-${b}`} className={i === 1 ? "border-b" : ""}>
                    {i === 0 && <th scope="rowgroup" rowSpan={2} className="px-3 py-2 text-left align-top font-medium">{variant}</th>}
                    <td className="px-3 py-2">{label}</td>
                    {run ? (
                      <>
                        <td className={td}><StatusBadge state={run.state} valid={run.record.validity.valid} /></td>
                        <td className={td}><MetricValue metric={run.record.metrics.silhouette} /></td>
                        <td className={td}><MetricValue metric={run.record.metrics.ari} /></td>
                        <td className={td}>{run.record.outputs.partition?.cluster_sizes
                          ? Object.entries(run.record.outputs.partition.cluster_sizes).map(([label, n]) => `${clusterLabel(clusterNames(run.record), label)} ${n}`).join(" · ") : "—"}</td>
                        <td className={td}>{formatSeconds((run.record.timing as { measured_pipeline_seconds?: number | null }).measured_pipeline_seconds ?? run.record.timing.end_to_end_seconds)}</td>
                        <td className="px-3 py-2 text-right">
                          <button type="button" className="press font-mono text-xs text-primary underline underline-offset-2" onClick={() => onOpen([run.run_id])}>
                            {shortId(run.run_id)}<span className="sr-only"> {variant} on {label}</span>
                          </button>
                        </td>
                      </>
                    ) : <td colSpan={6} className="reason px-3 py-2 text-muted-foreground">{missing(b)}</td>}
                  </tr>
                );
              }))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-muted-foreground">Fit costs are counted once, above. Method-specific costs are in each run's details.</p>
      </Section>
    </>
  );
}
