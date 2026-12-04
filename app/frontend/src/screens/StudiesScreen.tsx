// Saved notebook studies (#65): read-only views of what notebooks 05, 20, 21 and 22 saved.
// Nothing here runs a study, recomputes a value or fills in a missing one: unavailable is shown as such.
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ArrowLeft, CircleCheck, CircleHelp, CircleX, Download, FileWarning, TriangleAlert } from "lucide-react";
import type { ApiClient, StudyDetail, StudyKind, StudyKindEntry, StudyStatus } from "../api/types";
import { Section } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { describeError, humanReason } from "../state/format";
import type { Loadable } from "../state/loadable";
import { useSettings } from "../state/settings";

/* eslint-disable @typescript-eslint/no-explicit-any -- `result` is the documented per-kind shape */

const STATUS: Record<StudyStatus, { icon: typeof CircleCheck; tone: string; text: string }> = {
  completed: { icon: CircleCheck, tone: "text-success", text: "completed" },
  partial: { icon: TriangleAlert, tone: "text-warning", text: "partial" },
  failed: { icon: CircleX, tone: "text-destructive", text: "failed" },
  incomplete: { icon: CircleHelp, tone: "text-destructive", text: "incomplete" },
  malformed: { icon: FileWarning, tone: "text-destructive", text: "malformed" },
};

export function StudyStatusBadge({ status }: { status: string }) {
  const s = STATUS[status as StudyStatus] ?? STATUS.failed;
  return (
    <span className={cn("inline-flex items-center gap-1.5 text-sm font-medium", s.tone)}>
      <s.icon className="size-4 shrink-0" aria-hidden="true" />{s.text === status ? s.text : status}
    </span>
  );
}

const th = "px-3 py-2 text-left text-xs font-medium uppercase tracking-wide text-muted-foreground";
const td = "px-3 py-2 align-top";
const muted = "text-sm text-muted-foreground";
const mono = "rounded bg-muted px-1 font-mono text-xs break-token";

/** A number with the user's decimals; null / undefined is "—" (not saved), never 0. */
function useNum() {
  const { decimals } = useSettings().display;
  return (value: unknown, digits: number = decimals): string => {
    if (value === null || value === undefined || typeof value !== "number" || !Number.isFinite(value)) return "—";
    if (Number.isInteger(value)) return value.toLocaleString("en-US");
    return Math.abs(value) > 0 && Math.abs(value) < 10 ** -digits ? value.toExponential(2) : value.toFixed(digits);
  };
}

function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---- list ------------------------------------------------------------------------------------------
export function StudiesScreen({ api, onOpen }: { api: ApiClient; onOpen: (kind: StudyKind, studyId: string) => void }) {
  const [kinds, setKinds] = useState<Loadable<StudyKindEntry[]>>({ status: "loading" });
  const [reload, setReload] = useState(0);
  useEffect(() => {
    let cancelled = false;
    setKinds({ status: "loading" });
    api.listStudies().then(
      (data) => !cancelled && setKinds({ status: "ready", data }),
      (error) => !cancelled && setKinds({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, reload]);

  return (
    <>
      <Section title="Saved studies" id="studies-title"
        description="Results that notebooks saved under results/. Read-only: the app shows and exports them, but does not run these studies.">
        <p className={muted}>
          {api.mode === "live"
            ? <>The server reads them from its results folder (<code className={mono}>QCLUSTER_STUDIES_DIR</code>, default <code className={mono}>results/</code>). Run a notebook, or copy a saved study folder into the folder shown for its kind.</>
            : <>Fixture mode: trimmed copies of real notebook exports. Large files are left out and download only in live mode.</>}
        </p>
      </Section>
      {kinds.status === "loading" && <p role="status" className={muted}>Loading saved studies…</p>}
      {kinds.status === "error" && (
        <div role="alert" className="space-y-3">
          <p className="reason text-sm text-destructive">Could not load saved studies: {kinds.message}</p>
          <Button variant="outline" onClick={() => setReload((n) => n + 1)}>Try again</Button>
        </div>
      )}
      {kinds.status === "ready" && kinds.data.map((kind) => (
        <Section key={kind.kind} title={kind.title} id={`kind-${kind.kind}`} description={kind.description}>
          <p className={`${muted} mb-3`}>
            Notebook <code className={mono}>{kind.notebook}</code> · saved under <code className={mono}>{kind.folder}</code>
          </p>
          {kind.studies.length === 0 ? (
            <p className="rounded-lg border border-dashed px-4 py-6 text-center text-sm text-muted-foreground">
              No saved study. Run <code className={mono}>{kind.notebook}</code> (it writes <code className={mono}>{kind.folder}</code>), or copy a saved study folder there.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="stack-sm w-full text-sm [&_tbody_tr]:border-t">
                <thead><tr>
                  <th scope="col" className={th}>Study</th><th scope="col" className={th}>Status</th>
                  <th scope="col" className={th}>Code</th><th scope="col" className={th}>Files</th>
                  <th scope="col" className={th}><span className="sr-only">Open</span></th>
                </tr></thead>
                <tbody>
                  {kind.studies.map((s) => (
                    <tr key={s.study_id}>
                      <td data-label="Study" className={td}><code className={mono} title={s.study_id}>{s.study_id}</code>
                        <span className="block text-xs text-muted-foreground">{s.location}{s.saved_at ? ` · saved ${s.saved_at}` : ""}</span></td>
                      <td data-label="Status" className={td}><StudyStatusBadge status={s.status} />
                        {s.reason && <span className="reason clamp-2 block text-xs text-muted-foreground" title={s.reason}>{s.reason}</span>}</td>
                      <td data-label="Code" className={td}>{s.code_commit ? <code className={mono}>{s.code_commit.slice(0, 7)}</code> : <span className="text-muted-foreground">not recorded</span>}</td>
                      <td data-label="Files" className={`${td} tabular`}>{s.artifacts}</td>
                      <td className={`${td} text-right`}>
                        <Button variant="outline" size="sm" className="press" onClick={() => onOpen(kind.kind, s.study_id)}>
                          View<span className="sr-only"> study {s.study_id}</span>
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Section>
      ))}
    </>
  );
}

// ---- detail ----------------------------------------------------------------------------------------
export function StudyDetailScreen({ api, kind, studyId, onBack }: { api: ApiClient; kind: StudyKind; studyId: string; onBack: () => void }) {
  const [study, setStudy] = useState<Loadable<StudyDetail>>({ status: "loading" });
  useEffect(() => {
    let cancelled = false;
    setStudy({ status: "loading" });
    api.getStudy(kind, studyId).then(
      (data) => !cancelled && setStudy({ status: "ready", data }),
      (error) => !cancelled && setStudy({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, kind, studyId]);

  return (
    <>
      <Button variant="ghost" size="sm" className="press -ml-2 text-muted-foreground" onClick={onBack}>
        <ArrowLeft className="size-4" aria-hidden="true" />Back to saved studies
      </Button>
      {study.status === "loading" && <p role="status" className={muted}>Loading study…</p>}
      {study.status === "error" && <p role="alert" className="reason text-sm text-destructive">Could not load the study: {study.message}</p>}
      {study.status === "ready" && <StudyBody api={api} study={study.data} />}
    </>
  );
}

function StudyBody({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const r = study.result;
  return (
    <>
      <header className="space-y-2">
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <span className="font-medium">{study.title}</span><StudyStatusBadge status={study.status} />
        </div>
        <h2 id="study-title" className="text-2xl font-semibold tracking-tight">{headline(study)}</h2>
        {study.reason && <p role={study.result ? undefined : "alert"} className={cn("reason text-sm", study.result ? "text-warning" : "text-destructive")}>{study.reason}</p>}
        <p className={muted}>Study <code className={mono}>{study.study_id}</code> · {study.notebook} · <code className={mono}>results/{study.location}</code></p>
      </header>
      {r && r.notes?.length > 0 && (
        <ul className="space-y-1 rounded-lg border border-highlight/30 bg-accent px-4 py-3 text-sm text-accent-foreground">
          {r.notes.map((note: string) => <li key={note}>{note}</li>)}
        </ul>
      )}
      {!r && (
        <Section title="No results to show" id="no-results">
          <p className={muted}>The study's files could not be read as saved, so nothing is shown in their place. Fix or re-run the notebook, then reload.</p>
        </Section>
      )}
      {r && study.kind === "full_feature_pca" && <FullPcaView api={api} study={study} />}
      {r && study.kind === "zne" && <ZneView api={api} study={study} />}
      {r && study.kind === "pca_clustering" && <PcaClusteringView api={api} study={study} />}
      {r && study.kind === "two_feature_pca" && <TwoFeatureView api={api} study={study} />}
      {r && study.kind === "optimizer_comparison" && <OptimizerView api={api} study={study} />}
      <Provenance api={api} study={study} />
    </>
  );
}

function headline(study: StudyDetail): string {
  const r = study.result;
  if (!r) return `This ${study.status} study has no readable results.`;
  if (study.kind === "full_feature_pca") {
    const fits = r.components.flatMap((c: any) => c.fits);
    return `${fits.filter((f: any) => f.status === "completed").length} of ${fits.length} measured PCA fits completed at k = ${r.components.map((c: any) => c.k).join(" and ")}.`;
  }
  if (study.kind === "zne") {
    return r.instances.map((i: any) => `${i.label}: ${i.status}`).join(" · ");
  }
  if (study.kind === "pca_clustering") {
    const c = r.attempt_counts ?? {};
    return `${c.valid ?? "?"} valid, ${c.invalid ?? 0} invalid, ${c.failed ?? 0} failed and ${c.skipped ?? 0} skipped solver attempts.`;
  }
  if (study.kind === "optimizer_comparison") {
    const rows = r.summary as any[];
    const valid = rows.reduce((n, row) => n + (row.valid ?? 0), 0);
    const attempts = rows.reduce((n, row) => n + (row.attempts ?? 0), 0);
    return `COBYLA, SPSA and Adam on matched QAOA runs: ${valid} of ${attempts} attempts valid.`;
  }
  return "Earlier two-feature PCA study (one retained component).";
}

function StudyFigure({ api, study, path, caption }: { api: ApiClient; study: StudyDetail; path: string; caption: string }) {
  const listed = study.artifacts.find((a) => a.path === path);
  const [src, setSrc] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!listed?.present) return;
    let url: string | null = null;
    let cancelled = false;
    api.getStudyArtifact(study.kind, study.study_id, path)
      .then((blob) => { if (!cancelled) { url = URL.createObjectURL(blob); setSrc(url); } })
      .catch((e) => !cancelled && setError(describeError(e)));         // includes a browser without object URLs
    return () => { cancelled = true; if (url) URL.revokeObjectURL(url); };
  }, [api, study.kind, study.study_id, path, listed?.present]);
  if (!listed) return null;
  return (
    <figure className="space-y-2">
      {!listed.present && <p className={muted}>The figure {path} is listed but missing.</p>}
      {error && <p role="alert" className="reason text-sm text-destructive">Could not load {path}: {error}</p>}
      {src && <img src={src} alt={caption} className="max-w-full rounded-lg border bg-white" />}
      <figcaption className={muted}>{caption} <code className={mono}>{path}</code></figcaption>
    </figure>
  );
}

// ---- Notebook 20 -----------------------------------------------------------------------------------
function FullPcaView({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const num = useNum();
  const deg = (radians: number[] | null) => radians?.map((a) => `${(a * 180 / Math.PI).toFixed(1)}°`).join(", ") ?? "—";
  return (
    <>
      {study.result!.components.map((c: any) => (
        <Section key={c.k} title={`k = ${c.k} retained components`} id={`k-${c.k}`}
          description={`${c.completed ?? "?"} of ${c.attempted ?? "?"} measured fits completed${c.failed ? `, ${c.failed} failed` : ""}. Captured variance is the share of the scaled data's total variance in the subspace.`}>
          <div className="overflow-x-auto">
            <table className="w-full text-sm [&_tbody_tr]:border-t">
              <thead><tr>
                {["Fit", "Status", "Captured variance", "vs classical", "Projector distance", "Principal angles", "Pair-distance error",
                  "Discovery shots", "Tomography", "Postselection", "Simulator time"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}
              </tr></thead>
              <tbody>
                <tr>
                  <th scope="row" className={`${td} text-left font-medium`}>Classical PCA</th><td className={td}>exact</td>
                  <td className={`${td} tabular`}>{num(c.classical.captured_variance, 4)}</td>
                  <td className={td}>—</td><td className={td}>—</td><td className={td}>—</td><td className={td}>—</td><td className={td}>—</td><td className={td}>—</td><td className={td}>—</td>
                  <td className={`${td} tabular`}>{num(c.classical.fit_seconds, 4)} s fit</td>
                </tr>
                {c.fits.map((f: any) => (
                  <tr key={f.run_id ?? f.seed}>
                    <th scope="row" className={`${td} text-left font-medium`}>Measured, seed {f.seed}<span className="block font-mono text-xs font-normal text-muted-foreground" title={f.run_id}>{f.run_id?.slice(0, 8)}</span></th>
                    <td className={td}><StudyStatusBadge status={f.status === "completed" ? "completed" : "failed"} />{f.reason && <span className="reason block text-xs text-muted-foreground">{f.reason}</span>}</td>
                    <td className={`${td} tabular`}>{num(f.quantum_captured_variance, 4)}</td>
                    <td className={`${td} tabular`}>{f.quantum_captured_variance == null ? "—" : `${((f.quantum_captured_variance - c.classical.captured_variance) * 100).toFixed(2)} pp`}</td>
                    <td className={`${td} tabular`}>{num(f.projector_distance, 4)}</td>
                    <td className={`${td} tabular`}>{deg(f.principal_angles_radians)}</td>
                    <td className={`${td} tabular`}>{num(f.mean_pair_distance_absolute_error, 4)}</td>
                    <td className={`${td} tabular`}>{num(f.resources?.discovery_shots)}</td>
                    <td className={`${td} tabular`}>{f.resources ? `${num(f.resources.tomography_settings)} × ${num(f.resources.tomography_shots / Math.max(1, f.resources.tomography_settings))}` : "—"}</td>
                    <td className={`${td} tabular`}>{num(f.postselection_probability, 4)}</td>
                    <td className={`${td} tabular`}>{f.simulator_seconds == null ? "—" : `${num(f.simulator_seconds, 2)} s`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {c.reasons?.length > 0 && <p className="reason mt-3 text-sm text-destructive">Failures: {c.reasons.join("; ")}</p>}
        </Section>
      ))}
      <Section title="Captured variance" id="pca-figure"><StudyFigure api={api} study={study} path="variance.png" caption="Saved by Notebook 20." /></Section>
    </>
  );
}

// ---- Notebook 21 -----------------------------------------------------------------------------------
function ZneView({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const num = useNum();
  return (
    <>
      {study.result!.instances.map((i: any) => (
        <Section key={i.instance} title={i.label} id={`zne-${i.instance}`}
          description={i.status === "completed" ? "Estimates of the expected cost, scored against the exact ideal value." : undefined}
          actions={<StudyStatusBadge status={i.status === "completed" ? "completed" : i.status === "skipped" ? "partial" : "failed"} />}>
          {i.status !== "completed" && <p className="reason mb-3 text-sm text-warning">{humanReason(i.status)}: {i.reason ?? "no reason saved"}</p>}
          <dl className="mb-4 grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2">
            <div><dt className="text-muted-foreground">Diagnostic run</dt><dd><code className={mono}>{i.run_id}</code></dd></div>
            <div><dt className="text-muted-foreground">Exact ideal expected cost</dt><dd className="tabular">{num(i.exact_ideal_expectation, 4)}</dd></div>
            <div><dt className="text-muted-foreground">Frozen angles</dt><dd className="font-mono text-xs">{i.frozen_parameters ? (i.parameter_names ?? []).map((n: string, k: number) => `${n} = ${num(i.frozen_parameters[k], 4)}`).join(", ") : "—"}</dd></div>
            <div><dt className="text-muted-foreground">Angles from</dt><dd>{i.parameter_source?.run_id ? <code className={mono}>{i.parameter_source.run_id}</code> : i.instance === "fixture" ? "the fixture's fixed angles" : "—"}</dd></div>
            <div><dt className="text-muted-foreground">Seeds · shots per seed</dt><dd className="tabular">{i.seeds?.length ?? "—"} · {num(i.total_shots_per_seed)}</dd></div>
            <div><dt className="text-muted-foreground">Simulator executions · shots</dt><dd className="tabular">{num(i.resources?.diagnostic?.circuit_executions)} · {num(i.resources?.diagnostic?.shots)}</dd></div>
          </dl>
          {i.summary.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm [&_tbody_tr]:border-t">
                <caption className="mb-1 text-left text-sm font-medium">Error against the exact ideal value (cost units)</caption>
                <thead><tr>{["Method", "Bias (signed)", "Variance", "MAE", "RMSE", "Paired seeds", "Incomplete", "Shots"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
                <tbody>
                  {i.summary.map((row: any) => (
                    <tr key={row.method}>
                      <th scope="row" className={`${td} text-left font-medium`}>{row.method}</th>
                      <td className={`${td} tabular`}>{num(row.bias, 5)}</td><td className={`${td} tabular`}>{num(row.variance, 6)}</td>
                      <td className={`${td} tabular`}>{num(row.mae, 5)}</td><td className={`${td} tabular`}>{num(row.rmse, 5)}</td>
                      <td className={`${td} tabular`}>{num(row.paired)}</td><td className={`${td} tabular`}>{num(row.incomplete)}</td>
                      <td className={`${td} tabular`}>{num(row.shots)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {i.stages.length > 0 && (
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-sm [&_tbody_tr]:border-t">
                <caption className="mb-1 text-left text-sm font-medium">Circuits per noise scale</caption>
                <thead><tr>{["Condition", "Scale", "Gates", "Noise channels", "Executions", "Expectation", "Status", "Backend"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
                <tbody>
                  {i.stages.map((s: any) => (
                    <tr key={`${s.condition}-${s.scale}`}>
                      <td className={td}>{humanReason(s.condition)}</td><td className={`${td} tabular`}>{s.scale}</td>
                      <td className={`${td} tabular`} title={JSON.stringify(s.gates)}>{num(Object.values(s.gates ?? {}).reduce((a: number, b: any) => a + Number(b), 0))}</td>
                      <td className={`${td} tabular`}>{num(s.depolarizing_channels)}</td><td className={`${td} tabular`}>{num(s.circuit_executions)}</td>
                      <td className={`${td} tabular`}>{num(s.expectation, 4)}</td>
                      <td className={td}>{s.status}{s.reason && <span className="reason block text-xs text-muted-foreground">{s.reason}</span>}</td>
                      <td className={`${td} font-mono text-xs`}>{s.backend}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {i.incomplete_repeats.length > 0 && (
            <p className="reason mt-3 text-sm text-warning">{i.incomplete_repeats.length} of {i.repeats} seeds incomplete: {i.incomplete_repeats.map((x: any) => `seed ${x.seed} (${x.zne_reason ?? x.unmitigated_reason})`).join("; ")}</p>
          )}
          <div className="mt-4"><StudyFigure api={api} study={study} path={`${i.instance}_diagnostic.png`} caption="Diagnostic plot saved by Notebook 21." /></div>
        </Section>
      ))}
    </>
  );
}

// ---- Notebook 22 -----------------------------------------------------------------------------------
function PcaClusteringView({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const num = useNum();
  const r = study.result!;
  const dims = useMemo(() => [...new Set<number>(r.paired_summary.map((row: any) => row.components))].sort((a, b) => a - b), [r]);
  const range = (row: any, key: string, digits?: number) =>
    `${num(row[`${key}_delta_median`], digits)} [${num(row[`${key}_delta_min`], digits)}, ${num(row[`${key}_delta_max`], digits)}]`;
  const a = r.accounting ?? {};
  return (
    <>
      {dims.map((k) => (
        <Section key={k} title={`Downstream clustering at k = ${k}`} id={`clust-${k}`}
          description="Medians over matched pairs; Δ = quantum-assisted minus classical PCA, with [min, max]. Silhouette uses the scaled original 30 features; ARI uses diagnoses only after clustering.">
          <div className="overflow-x-auto">
            <table className="w-full text-sm [&_tbody_tr]:border-t">
              <thead><tr>
                {["Method", "Valid pairs", "Silhouette classical · quantum", "Silhouette Δ", "ARI classical · quantum", "ARI Δ", "Solver time Δ (s)", "Partition agreement (ARI)"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}
              </tr></thead>
              <tbody>
                {r.paired_summary.filter((row: any) => row.components === k).map((row: any) => (
                  <tr key={row.method}>
                    <th scope="row" className={`${td} text-left font-medium`}>{({ kmeans: "K-Means", spectral: "Spectral", qaoa: "QAOA" } as Record<string, string>)[row.method] ?? row.method}</th>
                    <td className={`${td} tabular`}>{num(row.quantum_valid_pairs)} / {num(row.planned_pairs)}
                      {(row.quantum_failed_pairs || row.quantum_not_attempted_pairs || row.quantum_invalid_pairs) ? <span className="block text-xs text-warning">{num(row.quantum_invalid_pairs)} invalid · {num(row.quantum_failed_pairs)} failed · {num(row.quantum_not_attempted_pairs)} not attempted</span> : null}</td>
                    <td className={`${td} tabular`}>{num(row.classical_silhouette_median)} · {num(row.quantum_silhouette_median)}</td>
                    <td className={`${td} tabular`}>{range(row, "silhouette")}</td>
                    <td className={`${td} tabular`}>{num(row.classical_ari_median)} · {num(row.quantum_ari_median)}</td>
                    <td className={`${td} tabular`}>{range(row, "ari")}</td>
                    <td className={`${td} tabular`}>{range(row, "solver_seconds", 4)}</td>
                    <td className={`${td} tabular`}>{num(row.partition_ari_median)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      ))}
      <Section title="Costs, kept separate" id="clust-costs"
        description="PCA fitting and measurement are charged once per fit, never inside a solver run. Times are simulator time.">
        <dl className="mb-4 grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2 lg:grid-cols-4">
          {[["Shared scaling", `${num(a.shared_scaling_seconds, 4)} s`], ["Subsets and bandwidth", `${num(a.shared_subset_and_bandwidth_seconds, 4)} s`],
            ["PCA fitting (all fits)", `${num(a.pca_fit_seconds, 3)} s`], ["PCA measurement shots", `${num(a.pca_shots_recorded)}${a.pca_shot_counts_complete === false ? " (incomplete)" : ""}`],
            ["Solvers (all runs)", `${num(a.downstream_solver_seconds, 3)} s`], ["Metrics", `${num(a.downstream_metrics_seconds, 3)} s`],
            ["Solver shots (QAOA)", num(a.downstream_shots)], ["Rotation checks", r.rotation_checks_passed === true ? "all passed" : r.rotation_checks_passed === false ? "some failed" : "—"]]
            .map(([k2, v]) => <div key={k2}><dt className="text-muted-foreground">{k2}</dt><dd className="tabular">{v}</dd></div>)}
        </dl>
        <div className="overflow-x-auto">
          <table className="w-full text-sm [&_tbody_tr]:border-t">
            <caption className="mb-1 text-left text-sm font-medium">PCA fits</caption>
            <thead><tr>{["Fit", "Branch", "k", "Seed", "Status", "Discovery shots", "Tomography shots (accepted · rejected)", "Fit time", "Solver runs"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
            <tbody>
              {r.fits.map((f: any) => (
                <tr key={f.representation_id}>
                  <td className={td}><code className={mono}>{f.representation_id}</code></td><td className={td}>{f.branch}</td>
                  <td className={`${td} tabular`}>{f.components}</td><td className={`${td} tabular`}>{f.representation_measurement_seed ?? "—"}</td>
                  <td className={td}>{f.status}{f.reason && <span className="reason block text-xs text-destructive">{f.reason}</span>}</td>
                  <td className={`${td} tabular`}>{num(f.discovery_shots)}</td>
                  <td className={`${td} tabular`}>{num(f.tomography_shots)} ({num(f.tomography_accepted_shots)} · {num(f.tomography_rejected_shots)})</td>
                  <td className={`${td} tabular`}>{num(f.charged_fit_seconds, 4)} s</td><td className={`${td} tabular`}>{num(f.solver_runs)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
      <Section title="Attempts that were not valid" id="clust-attempts">
        {r.not_valid_attempts.length === 0 ? <p className={muted}>None: every planned attempt produced a valid partition.</p> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm [&_tbody_tr]:border-t">
              <thead><tr>{["Attempt", "k", "Subset", "Method", "Branch", "Status", "Reason", "Run"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
              <tbody>
                {r.not_valid_attempts.map((x: any) => (
                  <tr key={x.attempt_id}>
                    <td className={`${td} font-mono text-xs`}>{x.attempt_id}</td><td className={td}>{x.components}</td><td className={td}>{x.subset_seed}</td>
                    <td className={td}>{x.method}</td><td className={td}>{x.branch}</td><td className={td}>{x.status}</td>
                    <td className={`${td} reason`}>{x.reason ?? "—"}</td><td className={td}>{x.run_id ? <code className={mono}>{x.run_id}</code> : "no run (skipped)"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className={`${muted} mt-3`}>Subsets (seed · samples · RBF bandwidth): {r.subsets.map((s: any) => `${s.seed} · ${s.sample_ids?.length ?? "?"} · ${num(s.sigma, 3)}`).join(" | ")}</p>
      </Section>
      <Section title="Paired quality" id="clust-figure"><StudyFigure api={api} study={study} path="paired_quality.png" caption="Report figure saved by Notebook 22." /></Section>
    </>
  );
}

// ---- Notebook 16 (QAOA optimizers) -----------------------------------------------------------------
const OPTIMIZER_NAMES: Record<string, string> = { cobyla: "QAOA + COBYLA", spsa: "QAOA + SPSA", adam: "QAOA + Adam" };
const CONDITION_TEXT: Record<string, string> = {
  exact_reference: "Exact-expectation training (no training shots)",
  ideal_finite_shot: "Finite-shot training (ideal simulator, sampled training)",
};

function OptimizerView({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const num = useNum();
  const r = study.result!;
  return (
    <>
      {(r.conditions as string[]).map((condition) => {
        const rows = (r.summary as any[]).filter((row) => row.condition === condition);
        return (
          <Section key={condition} title={CONDITION_TEXT[condition] ?? humanReason(condition)} id={`opt-${condition}`}
            description="Side by side on the same subsets and repeats. Medians over attempts.">
            <div className="overflow-x-auto">
              <table className="w-full text-sm [&_tbody_tr]:border-t">
                <thead><tr>{["Method", "Valid", "Silhouette", "ARI", "Optimizer time", "Circuit executions", "Shots", "Evaluations", "Exact expected cost", "Selected cost"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.optimizer}>
                      <th scope="row" className={`${td} text-left font-medium`}>{OPTIMIZER_NAMES[row.optimizer] ?? row.optimizer}</th>
                      <td className={`${td} tabular`}>{num(row.valid)} / {num(row.attempts)}{row.failed ? <span className="block text-xs text-destructive">{num(row.failed)} failed</span> : null}</td>
                      <td className={`${td} tabular`}>{num(row.silhouette)}</td><td className={`${td} tabular`}>{num(row.ari)}</td>
                      <td className={`${td} tabular`}>{row.median_optimizer_seconds == null ? "—" : `${num(row.median_optimizer_seconds, 3)} s`}</td>
                      <td className={`${td} tabular`}>{num(row.median_circuits)}</td><td className={`${td} tabular`}>{num(row.median_shots)}</td>
                      <td className={`${td} tabular`}>{num(row.median_evaluations)}</td>
                      <td className={`${td} tabular`}>{num(row.median_exact_expectation, 4)}</td><td className={`${td} tabular`}>{num(row.median_selected_assignment_cost, 4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-4"><StudyFigure api={api} study={study} path={`convergence_${condition}.png`} caption="Convergence plot saved by Notebook 16." /></div>
          </Section>
        );
      })}
      <Section title="Attempts" id="opt-attempts" description="Every attempt with its run ID; download the records below.">
        <div className="max-h-80 overflow-auto">
          <table className="w-full text-sm [&_tbody_tr]:border-t">
            <thead className="sticky top-0 bg-card"><tr>{["Run", "Condition", "Optimizer", "Subset", "Repeat", "Outcome", "Time", "Circuits", "Shots", "ARI"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
            <tbody>
              {(r.attempts as any[]).map((a) => (
                <tr key={a.run_id}>
                  <td className={td}><code className={mono}>{a.run_id?.slice(0, 12)}</code></td><td className={td}>{humanReason(a.condition)}</td>
                  <td className={td}>{a.optimizer}</td><td className={`${td} tabular`}>{a.subset_seed}</td><td className={`${td} tabular`}>{a.repeat}</td>
                  <td className={td}>{a.outcome ?? a.status}{a.reason && <span className="reason block text-xs text-muted-foreground">{a.reason}</span>}</td>
                  <td className={`${td} tabular`}>{num(a.optimizer_seconds, 3)} s</td>
                  <td className={`${td} tabular`}>{num((a.training_circuit_executions ?? 0) + (a.final_circuits ?? 0))}</td>
                  <td className={`${td} tabular`}>{num((a.training_shots ?? 0) + (a.final_shots ?? 0))}</td>
                  <td className={`${td} tabular`}>{num(a.ari)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
    </>
  );
}

// ---- Notebook 05 (earlier two-feature study) -------------------------------------------------------
function TwoFeatureView({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const num = useNum();
  return (
    <>
      <Section title="Summary by dataset and scaling" id="two-feature">
        <div className="overflow-x-auto">
          <table className="w-full text-sm [&_tbody_tr]:border-t">
            <thead><tr>{["Dataset", "Scaling", "Fits ok / attempted", "Metric", "Mean", "Std"].map((h) => <th key={h} scope="col" className={th}>{h}</th>)}</tr></thead>
            <tbody>
              {study.result!.summaries.map((row: any, n: number) => (
                <tr key={n}>
                  <td className={td}>{row.dataset}</td><td className={td}>{row.scaling}</td>
                  <td className={`${td} tabular`}>{num(row.successes)} / {num(row.attempts)}</td>
                  <td className={td}>{humanReason(row.metric)}</td><td className={`${td} tabular`}>{num(row.mean, 4)}</td><td className={`${td} tabular`}>{num(row.std_ddof0, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Section>
      <Section title="Figure" id="two-feature-figure"><StudyFigure api={api} study={study} path="pca_comparison.png" caption="Saved by Notebook 05." /></Section>
    </>
  );
}

// ---- provenance and downloads (every kind) ---------------------------------------------------------
function Provenance({ api, study }: { api: ApiClient; study: StudyDetail }) {
  const [message, setMessage] = useState<string | null>(null);
  const [showRuns, setShowRuns] = useState(false);
  const code = study.code ?? {};
  const commit = (code.commit ?? code.git_commit) as string | undefined;
  const dirty = (code.dirty ?? code.git_dirty) as boolean | undefined;
  const groups: [string, typeof study.artifacts][] = [
    ["Tables, figures and configuration", study.artifacts.filter((a) => !a.path.startsWith("runs/") && !a.path.startsWith("fits/"))],
    ["PCA fit records", study.artifacts.filter((a) => a.path.startsWith("fits/"))],
    ["Solver run records", study.artifacts.filter((a) => a.path.startsWith("runs/"))],
  ];
  const save = async (path: string) => {
    try {
      download(await api.getStudyArtifact(study.kind, study.study_id, path), `${study.study_id}-${path.replaceAll("/", "_")}`);
      setMessage(`Downloaded ${path}`);
    } catch (error) {
      setMessage(describeError(error));
    }
  };
  const fileButton = (a: (typeof study.artifacts)[number]) => (
    <Button key={a.path} variant="outline" size="sm" className="press h-auto min-h-8 max-w-full shrink whitespace-normal break-all py-1 text-left font-mono text-xs" disabled={!a.present}
      title={a.present ? `${a.bytes?.toLocaleString("en-US")} bytes` : "listed but missing"} onClick={() => void save(a.path)}>
      <Download className="size-3.5" aria-hidden="true" />{a.path}{!a.present && " (missing)"}
    </Button>
  );
  const facts: [string, ReactNode][] = [
    ["Study ID", <code className={mono}>{study.study_id}</code>],
    ["Code", commit ? <><code className={mono}>{commit.slice(0, 7)}</code>{dirty ? " (uncommitted changes)" : ""}</> : "not recorded"],
    ["Dataset checksum", study.dataset_sha256 ? <code className={mono}>{study.dataset_sha256.slice(0, 12)}…</code> : "—"],
    ["Configuration checksum", study.configuration_sha256 ? <code className={mono}>{study.configuration_sha256.slice(0, 12)}…</code> : "—"],
    ["Versions", Object.entries(study.versions ?? {}).map(([k, v]) => `${k} ${v}`).join(" · ") || "—"],
    ["Saved", study.saved_at ?? "—"],
  ];
  return (
    <Section title="Provenance and downloads" id="study-provenance">
      <dl className="grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2">
        {facts.map(([k, v]) => <div key={k}><dt className="text-muted-foreground">{k}</dt><dd className="break-token">{v}</dd></div>)}
      </dl>
      {study.configuration && (
        <details className="mt-4 text-sm">
          <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Configuration (JSON)</summary>
          <pre className="mt-2 max-h-80 overflow-auto rounded-md bg-muted p-3 font-mono text-xs">{JSON.stringify(study.configuration, null, 2)}</pre>
        </details>
      )}
      <div className="mt-5 space-y-4">
        {study.artifacts.length === 0 && <p className={muted}>No files can be served for this study.</p>}
        {groups.filter(([, items]) => items.length).map(([title, items]) => (
          <div key={title}>
            <h3 className="mb-2 text-sm font-medium">{title} ({items.length})</h3>
            {title === "Solver run records" && !showRuns
              ? <Button variant="ghost" size="sm" onClick={() => setShowRuns(true)}>Show {items.length} run files</Button>
              : <div className="flex flex-wrap gap-2">{items.map(fileButton)}</div>}
          </div>
        ))}
        <p role="status" className="reason text-sm text-muted-foreground">{message}</p>
      </div>
    </Section>
  );
}
