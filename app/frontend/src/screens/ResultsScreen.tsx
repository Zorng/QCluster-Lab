import { useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Download } from "lucide-react";
import { EXPORT_FILES, FIT_EXPORT, type RepresentationFit, type ApiClient, type ExportFile, type NoiseCondition, type RunEnvelope, type RunRecord } from "../api/types";
import { conditionOf } from "../api/fixtureClient";
import { PairedComparison } from "./PairedComparison";
import { DiagnosticsContext, ZnePanel, zneSourceBlocker } from "./Zne";
import { MetricChart, SeriesLegend, type Bar } from "../components/MetricCharts";
import { clusterLabel, clusterNames } from "../state/clusters";
import { ClusterSizes, CounterValue, CountersRow, MetricValue, Section, StatCard, StatusBadge } from "../components/common";
import { CircuitDiagram } from "../components/CircuitDiagram";
import { ProjectionPlot } from "../components/ProjectionPlot";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { METHOD_LABELS, describeError, formatNumber, formatSeconds, humanReason, shortId } from "../state/format";
import { NOISE_LABELS, OPTIMIZER_LABELS } from "../state/form";
import type { Loadable } from "../state/loadable";

const COST_NOTES: Record<string, string> = {
  kmeans: "K-Means SSE in its input space",
  spectral: "not reported: spectral clustering does not optimize a comparable cost",
  qaoa: "Similarity cut + balance penalty of the selected assignment",
  fixture: "Synthetic fixture objective",
};

interface Props {
  api: ApiClient;
  runIds: string[];
  onBack?: () => void;
  backLabel?: string;
  onOpen: (runIds: string[]) => void;
}

export function ResultsScreen({ api, runIds, onBack, backLabel = "Back to runs", onOpen }: Props) {
  const [runs, setRuns] = useState<Loadable<RunEnvelope[]>>({ status: "loading" });
  const shownKey = useRef<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    // Same runs from another source (the server, then the copy saved in this browser): keep showing them
    // while they are re-read, so the page never blanks under the user's pointer.
    const key = runIds.join(",");
    if (shownKey.current !== key) setRuns({ status: "loading" });
    shownKey.current = key;
    Promise.all(runIds.map((id) => api.getRun(id))).then(
      (data) => !cancelled && setRuns({ status: "ready", data }),
      (error) => !cancelled && setRuns({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, runIds]);

  return (
    <>
      {onBack && (
        <Button variant="ghost" size="sm" className="press -ml-2 text-muted-foreground" onClick={onBack}>
          <ArrowLeft className="size-4" aria-hidden="true" />{backLabel}
        </Button>
      )}
      {runs.status === "loading" && <p role="status" className="text-sm text-muted-foreground">Loading results…</p>}
      {runs.status === "error" && <p role="alert" className="reason text-sm text-destructive">Could not load the results: {runs.message}</p>}
      {runs.status === "ready" && (() => {
        // #78: a classical-versus-quantum PCA submission compares representations first (also when only one run saved a record).
        const paired = runs.data.length > 1 || runIds.length > 1 ? runs.data.find((r) => r.representation_comparison)?.representation_comparison : undefined;
        if (paired) return <PairedComparison runs={runs.data} comparison={paired} onOpen={onOpen} />;
        if (runs.data.length === 1) return <RunDetail key={runs.data[0].run_id} api={api} run={runs.data[0]} onOpen={onOpen} />;
        return runs.data.length > 1 ? <ComparisonTable runs={runs.data} onOpen={onOpen} /> : null;
      })()}
    </>
  );
}

/** A QAOA run's condition (#49), or null for other methods. */
function noiseOf(run: RunEnvelope): NoiseCondition | null {
  return run.method === "qaoa" ? conditionOf(run) : null;
}

/** Read from the record's own execution block, so an unfamiliar method is not mislabelled. */
function executionLabel(run: RunEnvelope): string {
  const execution = run.record.configuration.execution;
  if (run.record.kind === "fixture") return "Synthetic fixture run (predetermined outcome)";
  if (execution?.mode === "simulation") {
    const qubits = execution.qubits === undefined ? "" : ` · ${execution.qubits} qubits`;
    const condition = noiseOf(run);
    const kind = condition && condition !== "ideal" ? `Noisy simulation, ${NOISE_LABELS[condition].toLowerCase()}` : "Ideal simulation";
    return `${kind} (${execution.backend ?? "simulator"}) · hardware: ${execution.hardware ? "yes" : "no"}${qubits}`;
  }
  if (execution?.mode === "classical") return "Classical computation · no quantum resources";
  return `Execution mode: ${execution?.mode ?? "not recorded"}`;
}

/** The plain-language headline (from the Report design). */
function summarySentence(run: RunEnvelope): string {
  const r = run.record;
  const label = METHOD_LABELS[run.method] ?? humanReason(run.method);
  if (r.status === "failed") return `${label} failed before returning a partition.`;
  const sizes = r.outputs.partition?.cluster_sizes;
  const split = sizes ? `into groups of ${Object.values(sizes).join(" and ")}` : "but returned no groups";
  const condition = noiseOf(run);
  const how = r.kind === "fixture" ? "as a synthetic fixture"
    : condition === null ? "classically"
    : condition === "ideal" ? "on an ideal quantum simulator" : `on a simulator with ${NOISE_LABELS[condition].toLowerCase()}`;
  const fit = run.representation_fit;
  const on = fit?.available && fit.components
    ? `, using quantum-assisted PCA coordinates (k = ${fit.components}, fitted on ${fit.fit_population?.n_samples ?? "all"} samples)` : "";
  return `${label} split ${r.sample_ids.length} samples ${split} ${how}${on}.`;
}

/** Say plainly when an optimizer used its whole budget; keep the backend's own wording too. */
function optimizerSummary(r: RunRecord): string {
  const method = r.configuration.optimizer?.method;
  if (!method) return "fixed parameters (no optimizer)";
  const used = r.outputs.optimizer?.resources.objective_evaluations;
  const budget = r.configuration.budget?.max_objective_evaluations;
  const reason = humanReason(r.outputs.optimizer?.termination_reason);
  const usage = used != null && budget != null
    ? `${used} of ${budget} evaluations${used >= budget ? " (full budget used)" : ""}` : "";
  return [method.toUpperCase(), usage, reason && `stop reason: ${reason}`].filter(Boolean).join(" · ");
}

function Facts({ items, single }: { items: [string, ReactNode][]; single?: boolean }) {
  return (
    <dl className={`grid gap-x-8 gap-y-3 text-sm ${single ? "" : "sm:grid-cols-2"}`}>
      {items.map(([k, v]) => (
        <div key={k} className="min-w-0"><dt className="text-muted-foreground">{k}</dt><dd className="mt-0.5">{v}</dd></div>
      ))}
    </dl>
  );
}

const mono = "rounded bg-muted px-1 font-mono text-xs break-token";
const muted = "text-muted-foreground";
const tabContent = "mt-3 space-y-5 data-[state=inactive]:hidden";

function RunDetail({ api, run, onOpen }: { api: ApiClient; run: RunEnvelope; onOpen: (ids: string[]) => void }) {
  const [tab, setTab] = useState("overview");
  const diagnostics = useContext(DiagnosticsContext);
  const zneBlocker = run.method === "qaoa" ? zneSourceBlocker(run, diagnostics?.limits) : null;
  const r = run.record;
  const { partition, solver, qaoa } = r.outputs;
  const fs = qaoa?.final_sampling;
  const noise = r.configuration.execution?.noise ?? null;
  const parameters = r.configuration.parameters;
  const references = r.outputs.evaluation?.reference_labels;
  const referenceMap = references
    ? Object.fromEntries(references.sample_ids.map((id, i) => [id, references.diagnosis[i]]))
    : null;
  const selection = r.dataset.selection;
  const exact = qaoa?.exact_probability_expectation;

  return (
    <>
      <header className="space-y-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
          <span className="font-medium">{METHOD_LABELS[run.method] ?? run.method} · {r.kind}</span>
          <StatusBadge state={run.state} valid={r.validity.valid} />
          {r.validity.reason && r.validity.reason !== r.failure_reason && (
            <span className={`reason ${muted}`}>— {humanReason(r.validity.reason)}</span>)}
        </div>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <h2 id="run-title" className="max-w-3xl text-2xl font-semibold leading-tight tracking-tight text-balance sm:text-3xl">{summarySentence(run)}</h2>
          {run.method === "qaoa" && !zneBlocker && <Button variant="outline" onClick={() => setTab("zne")}>Apply ZNE</Button>}
        </div>
        {r.failure_reason && <p role="alert" className="reason text-sm text-destructive">Failure: {r.failure_reason}</p>}
        <p className="text-sm">{executionLabel(run)}</p>
        {run.representation_fit && (
          <p className="text-sm">{run.representation_fit.branch === "classical" ? "Classical PCA" : "Quantum-assisted PCA"} fit{" "}
            <code className={mono}>{run.representation_fit.representation_id}</code> has separate timing.</p>
        )}
        <p className={`text-sm ${muted}`}>
          Run <code className={mono}>{r.run_id}</code>
          {selection && <> · Dataset {r.dataset.id} · subset of {selection.n_samples} samples, seed {selection.seed} · labels used for selection: {String(selection.labels_used)}</>}
        </p>
      </header>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatCard label="Silhouette" hint="shared scaled space"><MetricValue metric={r.metrics.silhouette} /></StatCard>
        <StatCard label="ARI" hint="vs reference diagnoses"><MetricValue metric={r.metrics.ari} /></StatCard>
        <StatCard label="Own cost" hint="not comparable across methods"><CounterValue value={solver?.objective_value} emptyText="not reported" /></StatCard>
        <StatCard label="Time" hint="preprocessing → partition"><span className="tabular">{formatSeconds(r.timing.end_to_end_seconds)}</span></StatCard>
      </div>

      <Tabs value={tab} onValueChange={setTab}>
        <TabsList className="max-w-full overflow-x-auto">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          {qaoa && <TabsTrigger value="qaoa">QAOA</TabsTrigger>}
          {qaoa && <TabsTrigger value="circuit">Circuit</TabsTrigger>}
          {noise && <TabsTrigger value="noise">Noise</TabsTrigger>}
          {run.representation_fit && <TabsTrigger value="representation">Representation</TabsTrigger>}
          {run.method === "qaoa" && <TabsTrigger value="zne">ZNE</TabsTrigger>}
          <TabsTrigger value="resources">Resources</TabsTrigger>
          <TabsTrigger value="provenance">Provenance</TabsTrigger>
        </TabsList>

        <TabsContent value="overview" forceMount className={tabContent}>
          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_auto]">
            <Section title="Clusters" id="clusters-title" description="Group sizes of the returned partition">
              <ClusterSizes sizes={partition?.cluster_sizes} names={clusterNames(r)} />
              <p className={`mt-2 text-xs ${muted}`}>Named after clustering by each group's majority diagnosis; the methods never see diagnoses.</p>
              {partition?.singleton_count != null && <p className={`mt-3 text-sm ${muted}`}>Singletons: {partition.singleton_count}</p>}
              <div className="mt-5 border-t pt-4">
                <Facts single items={[
                  ["Davies–Bouldin", <span className={muted}><span className="italic">unavailable</span> (planned)</span>],
                  [`Own cost: ${COST_NOTES[run.method] ?? "method cost"}`, <CounterValue value={solver?.objective_value} emptyText="not reported" />],
                ]} />
              </div>
            </Section>
            <Section title="Display projection" id="projection-title">
              <ProjectionPlot projection={run.display_projection} sampleIds={r.sample_ids}
                labels={solver?.labels ?? null} references={referenceMap} names={clusterNames(r)} />
            </Section>
          </div>
        </TabsContent>

        {qaoa && (
          <TabsContent value="qaoa" forceMount className={tabContent}>
            <Section title="QAOA details" id="qaoa-title">
              {fs ? (
                <Facts items={[
                  ["Selected assignment", <><code className={mono}>{fs.selected?.bitstring ?? "none"}</code> · cost {formatNumber(fs.selected?.cost)} · {formatNumber(fs.selected?.count)} of {formatNumber(fs.shots)} shots</>],
                  ["Sampled mean cost", <>{formatNumber(fs.sampled_mean_cost)} <span className={muted}>(estimates the expectation; not the answer’s cost)</span></>],
                  ["Most frequent string", <><code className={mono}>{fs.most_frequent.bitstring}</code> · {formatNumber(fs.most_frequent.count)} shots <span className={muted}>(for contrast only)</span></>],
                  ["Two-group shots", `${formatNumber(fs.valid_shots)} of ${formatNumber(fs.shots)}`],
                  ["Selection policy", <code className={mono}>{fs.policy}</code>],
                  exact
                    ? [exact.distribution === "noise_configured" ? "Exact expected cost under the configured noise" : "Exact expected cost (ideal)",
                      <>{formatNumber(exact.value)} <span className={muted}>(uncharged simulator diagnostic)</span></>]
                    : ["Ideal expected cost", <>{formatNumber(qaoa.ideal_expected_cost)} <span className={muted}>(uncharged simulator diagnostic)</span></>],
                  ["Circuit", `${qaoa.circuit.resources.qubits} qubits · ${qaoa.circuit.p} ${qaoa.circuit.p === 1 ? "layer" : "layers"} · ${qaoa.circuit.resources.rzz_per_layer} two-qubit gates per layer`],
                  ["Optimizer", optimizerSummary(r)],
                  ...(parameters?.mode === "fixed" && parameters.fixed ? [["Frozen angles",
                    <span className="font-mono text-xs">{parameters.names.map((n, i) => `${n} = ${parameters.fixed![i].toFixed(4)}`).join(" · ")}</span>] as [string, ReactNode]] : []),
                ]} />
              ) : <p className={`text-sm ${muted}`}>No final sampling: the run ended before it.</p>}
            </Section>
          </TabsContent>
        )}

        {qaoa && (
          <TabsContent value="circuit" forceMount className={tabContent}>
            <Section title="Simulated circuit" id="circuit-title"
              description="Rebuilt from this run's record.">
              <CircuitDiagram record={r} />
            </Section>
          </TabsContent>
        )}

        {noise && (
          <TabsContent value="noise" forceMount className={tabContent}>
            <Section title="Noise model" id="noise-title"
              description={parameters?.mode === "fixed" ? "Noise applied at frozen angles." : "Noise applies during training and final sampling."}>
              <div className="space-y-5 text-sm">
                {parameters?.source_run_id && (
                  <p>Angles copied from{" "}
                    <button type="button" className="press font-mono text-xs text-primary underline underline-offset-2" onClick={() => onOpen([parameters.source_run_id!])}>
                      {shortId(parameters.source_run_id)}
                    </button></p>
                )}
                <div>
                  <h3 className="font-medium">Gate noise</h3>
                  {noise.gate ? (
                    <p className="mt-1">{humanReason(noise.gate.channel)}, {humanReason(noise.gate.placement)}: p = {noise.gate.after_one_qubit} after each one-qubit gate,
                      p = {noise.gate.per_wire_after_two_qubit} per wire after each two-qubit gate{noise.gate.source && <span className={muted}> · {noise.gate.source}</span>}</p>
                  ) : <p className={`mt-1 ${muted}`}>off</p>}
                </div>
                <div>
                  <h3 className="font-medium">Readout noise</h3>
                  {noise.readout ? (
                    <>
                      <p className={`mt-1 ${muted}`}>{humanReason(noise.readout.channel)}, {humanReason(noise.readout.placement)}. {noise.readout.source}</p>
                      <div className="mt-2 overflow-x-auto rounded-md border">
                        <table className="w-full text-sm">
                          <thead className="bg-muted text-left text-xs text-muted-foreground">
                            <tr><th scope="col" className="px-3 py-1.5">Wire</th><th scope="col" className="px-3 py-1.5 text-right">P(read 0 | prepared 1)</th><th scope="col" className="px-3 py-1.5 text-right">P(read 1 | prepared 0)</th></tr>
                          </thead>
                          <tbody>
                            {noise.readout.wires.map((w) => (
                              <tr key={w.wire} className="border-t"><td className="px-3 py-1">{w.wire}</td><td className="tabular px-3 py-1 text-right">{w.p_meas0_prep1}</td><td className="tabular px-3 py-1 text-right">{w.p_meas1_prep0}</td></tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  ) : <p className={`mt-1 ${muted}`}>off</p>}
                </div>
              </div>
            </Section>
          </TabsContent>
        )}

        {run.representation_fit && (
          <TabsContent value="representation" forceMount className={tabContent}>
            <RepresentationView fit={run.representation_fit} />
          </TabsContent>
        )}

        {run.method === "qaoa" && (
          <TabsContent value="zne" className={tabContent}>
            <ZnePanel mode={api.mode} run={run} />
          </TabsContent>
        )}

        <TabsContent value="resources" forceMount className={tabContent}>
          <Section title="Resources and time" id="resources-title">
            <div className="overflow-x-auto">
              <table className="stack-sm w-full text-sm">
                <thead className="border-b text-xs uppercase tracking-wide text-muted-foreground">
                  <tr><th scope="col" className="px-3 py-2 text-left font-medium">Phase</th><th scope="col" className="px-3 py-2 text-right font-medium">Circuits</th><th scope="col" className="px-3 py-2 text-right font-medium">Shots</th><th scope="col" className="px-3 py-2 text-right font-medium">Objective evaluations</th><th scope="col" className="px-3 py-2 text-right font-medium">Gradients</th></tr>
                </thead>
                <tbody>
                  <CountersRow label="Training" counters={r.resources.training} />
                  <CountersRow label="Final sampling" counters={r.resources.final} />
                  <CountersRow label="Total" counters={r.resources.total} />
                </tbody>
              </table>
            </div>
            <div className="mt-4 space-y-1 text-sm">
              {Object.entries(r.resources.unavailable).map(([phase, note]) => <p key={phase} className={muted}>{phase}: {note}</p>)}
              <p>{formatSeconds(r.timing.end_to_end_seconds)} from preprocessing to partition · metrics {formatSeconds(r.timing.metrics_seconds)}
                <span className={muted}> (boundary: {r.timing.boundary})</span></p>
              <p className={muted}>Stages: {Object.entries(r.timing.components_seconds).map(([k, v]) => `${k} ${formatSeconds(v)}`).join(" · ") || "none recorded"}</p>
            </div>
          </Section>
        </TabsContent>

        <TabsContent value="provenance" forceMount className={tabContent}>
          <Section title="Provenance and export" id="export-title">
            <Facts items={[
              ["Commit", <><code className={mono}>{r.code.commit?.slice(0, 7) ?? "unknown"}</code>{r.code.dirty ? " (uncommitted changes)" : ""}</>],
              ["Dataset checksum", r.dataset.sha256 ? <code className={mono}>{r.dataset.sha256.slice(0, 8)}…</code> : "none (synthetic)"],
              ["Seeds", <span className="font-mono text-xs break-token">{Object.entries(r.seeds).map(([k, v]) => `${k}=${v ?? "unused"}`).join(", ")}</span>],
            ]} />
            <details className="mt-4 text-sm">
              <summary className={`cursor-pointer ${muted} hover:text-foreground`}>Configuration snapshot (JSON)</summary>
              <pre className="mt-2 max-h-80 overflow-auto rounded-md bg-muted p-3 font-mono text-xs">{JSON.stringify(r.configuration, null, 2)}</pre>
            </details>
            <Exports api={api} runId={r.run_id} files={[...EXPORT_FILES, ...(run.links[FIT_EXPORT] ? [FIT_EXPORT] : [])]} />
          </Section>
        </TabsContent>
      </Tabs>
    </>
  );
}

/** The quantum-assisted PCA fit this run reused (#71): settings, population and its own cost. */
function RepresentationView({ fit }: { fit: RepresentationFit }) {
  if (!fit.available) {
    return <Section title="Representation fit" id="fit-title"><p role="alert" className="reason text-sm text-destructive">
      Fit {fit.representation_id}: {fit.reason}</p></Section>;
  }
  const res = fit.resources;
  const rejected = res?.tomography_shots != null && res.tomography_accepted_shots != null ? res.tomography_shots - res.tomography_accepted_shots : null;
  const t = fit.timing ?? {};
  return (
    <Section title="Representation fit" id="fit-title"
      description="Fitted once on the full dataset and reused by every run. Simulated, not hardware.">
      <Facts items={[
        ["Fit", <code className={mono}>{fit.representation_id}</code>],
        ["Status", <StatusBadge state={fit.status === "completed" ? "completed" : "failed"} />],
        ["Retained dimensions", fit.components],
        ["Measurement seed", fit.quantum_seed ?? "—"],
        ["Fitted on", `${fit.fit_population?.n_samples} samples × ${fit.fit_population?.n_features} features, ${fit.fit_population?.scaling} (labels not used)`],
        ["Clustered here", "the selected subset only (see Overview)"],
        ["Preset", <code className={mono}>{fit.preset}</code>],
        ["Fit input", fit.fit_input_sha256 ? <code className={mono}>{fit.fit_input_sha256.slice(0, 12)}…</code> : "—"],
      ]} />
      <div className="mt-5 overflow-x-auto">
        <table className="w-full text-sm">
          <caption className="mb-1 text-left text-sm font-medium">Fit cost (charged here, not to any clustering run)</caption>
          <tbody className="[&_tr]:border-t">
            {([
              ["Discovery shots", res?.discovery_shots],
              ["Tomography settings", res?.tomography_settings],
              ["Tomography shots (all)", res?.tomography_shots],
              ["… accepted after postselection", res?.tomography_accepted_shots],
              ["… rejected (still counted)", rejected],
              ["Fit time", t.charged_fit_seconds == null ? null : `${t.charged_fit_seconds.toFixed(3)} s`],
              ["Shared scaling time", t.shared_scaling_seconds == null ? null : `${t.shared_scaling_seconds.toFixed(4)} s`],
            ] as [string, number | string | null | undefined][]).map(([label, value]) => (
              <tr key={label}><th scope="row" className="px-3 py-1.5 text-left font-normal text-muted-foreground">{label}</th>
                <td className="tabular px-3 py-1.5">{value == null ? "—" : typeof value === "number" ? value.toLocaleString("en-US") : value}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      {fit.feature_order && (
        <details className="mt-4 text-sm">
          <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Feature order ({fit.feature_order.length})</summary>
          <p className="mt-2 font-mono text-xs">{fit.feature_order.join(", ")}</p>
        </details>
      )}
      {fit.feature_panel && <p className="mt-3 text-sm text-muted-foreground">
        Planned fit: {fit.feature_panel.feature_register_qubits} feature qubits · {fit.feature_panel.phase_estimation_qubits} phase qubits ·{" "}
        {fit.feature_panel.planned_total_shots.toLocaleString("en-US")} shots.</p>}
    </Section>
  );
}

function Exports({ api, runId, files }: { api: ApiClient; runId: string; files: ExportFile[] }) {
  const [message, setMessage] = useState<string | null>(null);
  const download = async (file: ExportFile) => {
    try {
      const blob = await api.exportFile(runId, file);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${runId}-${file}`;
      document.body.appendChild(link);   // Firefox ignores clicks on detached links
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);   // let the browser start reading first
      setMessage(`Downloaded ${runId}-${file}`);
    } catch (error) {
      setMessage(describeError(error));
    }
  };
  return (
    <div className="mt-5 flex flex-wrap items-center gap-2">
      {files.map((file) => (
        <Button key={file} variant="outline" size="sm" className="press" onClick={() => void download(file)}>
          <Download className="size-4" aria-hidden="true" />{file}
        </Button>
      ))}
      <span role="status" className="reason text-sm text-muted-foreground">{message}</span>
    </div>
  );
}

/** Rows of the comparison table: one label and one renderer each, so they cannot drift apart. */
type Row = { label: string; render: (run: RunEnvelope) => ReactNode; emphasis?: boolean };
const COMPARISON_ROWS: Row[] = [
  { label: "Status", render: (run) => <StatusBadge state={run.state} valid={run.record.validity.valid} /> },
  { label: "Cluster sizes", render: (run) => {
    const sizes = run.record.outputs.partition?.cluster_sizes;
    const names = clusterNames(run.record);
    return sizes ? Object.entries(sizes).map(([label, n]) => `${clusterLabel(names, label)} ${n}`).join(" · ") : "—";
  } },
  { label: "Silhouette", render: (run) => <MetricValue metric={run.record.metrics.silhouette} /> },
  { label: "ARI", render: (run) => <MetricValue metric={run.record.metrics.ari} /> },
  { label: "Own cost (not comparable across methods)",
    render: (run) => <CounterValue value={run.record.outputs.solver?.objective_value} emptyText="not reported" /> },
  { label: "Time", render: (run) => formatSeconds(run.record.timing.end_to_end_seconds) },
  { label: "Circuits", render: (run) => <CounterValue value={run.record.resources.total.circuit_executions} /> },
  { label: "Shots", render: (run) => <CounterValue value={run.record.resources.total.shots} /> },
];

const exactOf = (run: RunEnvelope) => run.record.outputs.qaoa?.exact_probability_expectation?.value ?? null;

/** The angles a QAOA run actually sampled with (frozen, or what its optimizer ended on). */
const anglesOf = (run: RunEnvelope) => run.record.outputs.qaoa?.parameters
  ?? (run.record.configuration.parameters?.mode === "fixed" ? run.record.configuration.parameters.fixed : null);

function noisePairReason(noisy: RunEnvelope, ideal: RunEnvelope): string | null {
  const [left, right] = [noisy.record, ideal.record];
  const [angles, reference] = [anglesOf(noisy), anglesOf(ideal)];
  if (!angles?.length || !reference || angles.length !== reference.length || angles.some((value, i) => value !== reference[i])) {
    return "different angles";
  }
  const source = left.configuration.parameters?.source_run_id ?? null;
  const idealSource = right.configuration.parameters?.source_run_id ?? null;
  if (left.configuration.parameters?.mode !== "fixed"
      || (right.configuration.parameters?.mode !== "fixed" && source !== ideal.run_id)
      || (source !== ideal.run_id && source !== idealSource)) return "different angle sources";

  const sameArray = (a: unknown, b: unknown) => Array.isArray(a) && Array.isArray(b) && JSON.stringify(a) === JSON.stringify(b);
  const shape = (run: RunEnvelope) => run.record.configuration.qaoa as { p?: number; penalty?: number; final_shots?: number } | undefined;
  const objective = (run: RunEnvelope) => run.record.configuration.objective as Record<string, unknown> | undefined;
  const graph = (run: RunEnvelope) => run.record.outputs.graph as { sample_ids?: string[]; weights?: number[][] } | undefined;
  const a = shape(noisy), b = shape(ideal);
  if (!a?.p || a.penalty == null || a.p !== b?.p || a.penalty !== b.penalty
      || !objective(noisy)?.name || ["name", "version", "direction", "formula", "constants"].some(
        (key) => objective(noisy)?.[key] !== objective(ideal)?.[key])) return "different objectives or circuit depths";
  if (left.dataset.id !== right.dataset.id || left.dataset.sha256 !== right.dataset.sha256
      || !sameArray(left.sample_ids, right.sample_ids)
      || !sameArray(graph(noisy)?.sample_ids, left.sample_ids)
      || !sameArray(graph(ideal)?.sample_ids, right.sample_ids)
      || !sameArray(graph(noisy)?.weights, graph(ideal)?.weights)) return "different or missing graph data";
  if (left.dataset.selection?.seed !== right.dataset.selection?.seed || left.seeds.final_sampling !== right.seeds.final_sampling
      || a.final_shots !== b.final_shots) return "different sampling settings";
  return null;
}

/** Extra rows when QAOA runs differ in noise. A shift from ideal is shown only between runs at the same angles. */
function noiseRows(pairs: Map<string, { ideal?: RunEnvelope; reason: string }>): Row[] {
  if (!pairs.size) return [];
  return [
    { label: "Angles", render: (run) => run.method !== "qaoa" ? "—" : run.record.configuration.parameters?.mode === "fixed" ? "frozen" : "optimized" },
    { label: "Exact expected cost (under its own noise)", emphasis: true, render: (run) => <CounterValue value={exactOf(run)} emptyText="—" /> },
    { label: "Shift from ideal at the same angles", emphasis: true, render: (run) => {
      if (run.method !== "qaoa" || noiseOf(run) === "ideal") return "—";
      const pair = pairs.get(run.run_id);
      const ideal = pair?.ideal;
      if (!ideal) return <span className="text-muted-foreground">not comparable: {pair?.reason}</span>;
      const [a, b] = [exactOf(run), exactOf(ideal)];
      if (a === null || b === null) return "—";
      const d = a - b;
      return <span className="tabular">{d >= 0 ? "+" : "−"}{Math.abs(d).toFixed(3)}</span>;
    } },
    { label: "Shots that sampled the selected partition", emphasis: true, render: (run) => {
      const fs = run.record.outputs.qaoa?.final_sampling;
      if (!fs?.selected || fs.selected.count == null) return "—";
      return <span className="tabular">{fs.selected.count.toLocaleString("en-US")} of {fs.shots.toLocaleString("en-US")} ({(100 * fs.selected.count / fs.shots).toFixed(1)}%)</span>;
    } },
    { label: "Selected assignment cost", render: (run) => <CounterValue value={run.record.outputs.qaoa?.final_sampling?.selected?.cost} emptyText="—" /> },
  ];
}

const METHOD_ORDER = ["kmeans", "spectral", "qaoa"];
const rank = (method: string) => (METHOD_ORDER.indexOf(method) + 4) % 4;   // unknown methods last

/** The run's method, with what tells same-method runs apart (optimizer, noise). */
function runLabel(run: RunEnvelope): { label: string; sublabel?: string } {
  const optimizer = run.method === "qaoa" ? run.record.configuration.optimizer?.method : undefined;
  const condition = noiseOf(run);
  const branch = run.representation_comparison ? run.representation_fit?.branch : undefined;
  const extra = [branch && (branch === "quantum" ? "quantum-assisted PCA" : "classical PCA"),
    optimizer && (OPTIMIZER_LABELS[optimizer] ?? optimizer), condition && condition !== "ideal" ? NOISE_LABELS[condition] : null].filter(Boolean);
  return { label: METHOD_LABELS[run.method] ?? run.method, sublabel: extra.length ? extra.join(" · ") : undefined };
}

export function RunCharts({ runs, series, legend }: { runs: RunEnvelope[]; series?: (run: RunEnvelope) => number; legend?: string[] }) {
  const bar = (run: RunEnvelope, value: number | null | undefined, reason?: string | null): Bar => ({
    key: run.run_id, ...runLabel(run), value: value ?? null, reason: reason ?? (value == null ? "not reported" : null), series: series?.(run) });
  return (
    <Section title="At a glance" id="charts-title" description="Each chart has its own scale. Exact values are in the table below; hover or focus a bar for its value.">
      {legend && <div className="mb-3"><SeriesLegend names={legend} /></div>}
      <div className="grid gap-3 md:grid-cols-2">
        <MetricChart title="Silhouette" note="Separation in the shared scaled feature space (−1 to 1, higher is better)" kind="score"
          bars={runs.map((r) => bar(r, r.record.metrics.silhouette?.value, r.record.metrics.silhouette?.reason))} />
        <MetricChart title="ARI" note="Agreement with the diagnoses, scored after clustering (1 = perfect, 0 = chance)" kind="score"
          bars={runs.map((r) => bar(r, r.record.metrics.ari?.value, r.record.metrics.ari?.reason))} />
        <MetricChart title="Time" note="Time to partition, including setup attributed to the run" kind="seconds"
          bars={runs.map((r) => bar(r, r.record.timing.end_to_end_seconds))} />
        <MetricChart title="Shots" note="Quantum measurements; classical methods use none" kind="count"
          bars={runs.map((r) => bar(r, r.record.resources.total.shots ?? (r.method === "qaoa" ? null : 0)))} />
      </div>
    </Section>
  );
}

function ComparisonTable({ runs: given, onOpen }: { runs: RunEnvelope[]; onOpen: (ids: string[]) => void }) {
  // K-Means, then spectral clustering, then QAOA (stable within a method).
  const runs = [...given].sort((a, b) => rank(a.method) - rank(b.method));
  const ideals = runs.filter((run) => noiseOf(run) === "ideal" && run.state === "completed");
  const pairs = new Map<string, { ideal?: RunEnvelope; reason: string }>();
  for (const run of runs) {
    if (!noiseOf(run) || noiseOf(run) === "ideal") continue;
    let reason = "no ideal reference in this comparison";
    for (const ideal of ideals) {
      const mismatch = noisePairReason(run, ideal);
      if (mismatch === null) {
        pairs.set(run.run_id, { ideal, reason: "" });
        break;
      }
      reason = mismatch;
    }
    if (!pairs.has(run.run_id)) pairs.set(run.run_id, { reason });
  }
  const extra = noiseRows(pairs);
  const paired = pairs.size > 0 && [...pairs.values()].every((pair) => pair.ideal);
  // When runs differ in noise, what noise changes comes first; the clustering rows follow.
  const rows = extra.length
    ? [COMPARISON_ROWS[0], ...extra.filter((r) => r.emphasis), ...COMPARISON_ROWS.slice(1), ...extra.filter((r) => !r.emphasis)]
    : COMPARISON_ROWS;
  return (
    <>
    <RunCharts runs={runs} />
    <Section title="Comparison" id="comparison-title"
      description={paired
        ? "For each matched ideal reference, only the noise differs."
        : extra.length
          ? runs.some((run) => noiseOf(run) && noiseOf(run) !== "ideal" && run.record.configuration.parameters?.mode === "optimized")
            ? "Each run trained its own angles where optimization was enabled. A noise-only shift requires a matched ideal reference."
            : "A noise-only shift requires a matched ideal reference."
          : "One column per run, same subset. Never averaged."}>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b">
              <th scope="col" className="px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-muted-foreground">Measure</th>
              {runs.map((run) => {
                const condition = noiseOf(run);
                return (
                  <th key={run.run_id} scope="col" className="px-3 py-2 text-left align-bottom font-medium">
                    {METHOD_LABELS[run.method] ?? run.method}
                    {run.method === "qaoa" && run.record.configuration.optimizer?.method && (
                      <span className="block text-xs font-normal text-muted-foreground">{OPTIMIZER_LABELS[run.record.configuration.optimizer.method] ?? run.record.configuration.optimizer.method}</span>)}
                    {extra.length > 0 && condition && <span className="block text-xs font-normal text-muted-foreground">{NOISE_LABELS[condition]}</span>}
                    <button type="button" className="press block font-mono text-xs font-normal text-primary underline underline-offset-2" onClick={() => onOpen([run.run_id])}>
                      {shortId(run.run_id)}
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.label} className={`border-b last:border-0 ${row.emphasis ? "bg-accent/60" : ""}`}>
                <th scope="row" className={`px-3 py-2 text-left ${row.emphasis ? "font-medium text-foreground" : "font-normal text-muted-foreground"}`}>{row.label}</th>
                {runs.map((run) => <td key={run.run_id} className="tabular px-3 py-2">{row.render(run)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {extra.length > 0 && (
        <p className="mt-3 text-sm text-muted-foreground">
          The expected cost is computed from each run's exact output distribution, so it has no sampling error.
          {paired ? " At the same angles, the shift is the effect of noise alone." : " A shift from ideal is shown only between runs at the same angles."}
          {" "}The selected assignment, and so Silhouette and ARI, can stay the same in every condition: noise moves probability
          between bitstrings (see how many shots still found the selected partition), but the lowest-cost sampled
          partition may not change.
        </p>
      )}
    </Section>
    </>
  );
}
