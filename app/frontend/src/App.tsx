import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Atom, FlaskConical, History, Menu, Pencil, Plus, Settings as SettingsIcon, type LucideIcon } from "lucide-react";
import { createApiClient } from "./api";
import { ApiError, type ApiClient, type Capabilities, type DatasetSummary, type DatasetValidation, type ZneLimits, type ZneRequest } from "./api/types";
import { ModeIndicator, SimulationIndicator } from "./components/Indicators";
import { Sheet, SheetContent, SheetDescription, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { DataToggle } from "./components/DataToggle";
import { DatasetScreen } from "./screens/DatasetScreen";
import { ExperimentScreen } from "./screens/ExperimentScreen";
import { HistoryScreen, type HistoryView } from "./screens/HistoryScreen";
import { ExperimentSummary, ReviewStage, StageFrame, Stepper } from "./screens/Pipeline";
import { StoredResults, type StoredResultsOptions } from "./screens/StoredResults";
import { DiagnosticsContext, type DiagnosticsApi } from "./screens/Zne";
import { SettingsScreen } from "./screens/SettingsScreen";
import { FeatureSelection, RepresentationStage, ScalingStage } from "./screens/stages";
import { SettingsContext, loadSettings, saveSettings, type Settings } from "./state/settings";
import { describeError } from "./state/format";
import { defaultForm, serializeForm, validateForm, type FormState } from "./state/form";
import {
  STAGES, STAGE_LABELS, configFingerprint, errorsFor, freshWizard, summaryItems, upstreamFingerprint,
  type Stage, type WizardState,
} from "./state/experiment";
import { loadExperiments } from "./state/history";
import { ExperimentStore, type StoredExperiment } from "./storage/experiments";
import { migrateLegacy, needsSync, newEntry, syncExperiment } from "./storage/sync";
import type { Loadable } from "./state/loadable";

type View = "pipeline" | "history" | "settings";
const NAV: { id: View; label: string; icon: LucideIcon }[] = [
  { id: "pipeline", label: "New experiment", icon: FlaskConical },
  { id: "history", label: "Experiment history", icon: History },
  { id: "settings", label: "Settings", icon: SettingsIcon },
];

function newKey(): string {
  return globalThis.crypto?.randomUUID?.() ?? `key-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function App({ api: injected, pollIntervalMs = 800 }: { api?: ApiClient; pollIntervalMs?: number }) {
  const api = useMemo(() => injected ?? createApiClient(), [injected]);
  const [view, setView] = useState<View>("pipeline");
  const [wizard, setWizard] = useState<WizardState>(freshWizard);
  const [historyView, setHistoryView] = useState<HistoryView>({ kind: "list", tab: "experiments" });
  // Browser-owned history (#76): IndexedDB, one database for live runs and another for demonstrations.
  const [store, setStore] = useState<ExperimentStore | null>(null);
  const [storageError, setStorageError] = useState<string | null>(null);
  const [experiments, setExperiments] = useState<StoredExperiment[]>([]);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [datasets, setDatasets] = useState<Loadable<DatasetSummary[]>>({ status: "loading" });
  const [datasetId, setDatasetId] = useState("wdbc");
  const [validation, setValidation] = useState<Loadable<DatasetValidation>>({ status: "idle" });
  const [attempt, setAttempt] = useState(0);
  const [form, setForm] = useState<FormState | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [comparisonId, setComparisonId] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [settings, setSettings] = useState<Settings>(() => loadSettings());
  const runDefaults = useRef(settings.runDefaults);
  runDefaults.current = settings.runDefaults;
  const changeSettings = (next: Settings) => { setSettings(next); saveSettings(next); };

  // Display settings act on <html>: the dark theme class and a reduced-motion switch.
  useEffect(() => {
    const { theme, motion } = settings.display;
    const media = globalThis.matchMedia?.("(prefers-color-scheme: dark)");
    const apply = () => {
      const dark = theme === "dark" || (theme === "system" && !!media?.matches);
      document.documentElement.classList.toggle("dark", dark);
      document.documentElement.style.colorScheme = dark ? "dark" : "light";
      document.documentElement.classList.toggle("reduce-motion", motion === "reduce");
    };
    apply();
    media?.addEventListener?.("change", apply);
    return () => media?.removeEventListener?.("change", apply);
  }, [settings.display]);
  const keyRef = useRef<string | null>(null);
  const diagnosticKeys = useRef(new Map<string, string>());
  const inFlight = useRef(false);
  const mainRef = useRef<HTMLElement>(null);
  const shownScreen = useRef<string | null>(null);

  // After a screen or stage change, move focus to its first heading (screen readers and keyboards
  // otherwise stay on the button that was pressed). Not on first load, so the page isn't scrolled.
  // Keyed on the screen actually shown, so StrictMode's double effect run cannot count as a change.
  const screenKey = view === "pipeline" ? `pipeline:${wizard.current}`
    : view === "history" ? `history:${JSON.stringify(historyView)}` : view;
  useEffect(() => {
    const first = shownScreen.current === null;
    if (shownScreen.current === screenKey) return;
    shownScreen.current = screenKey;
    if (first) return;
    const heading = mainRef.current?.querySelector<HTMLElement>("h2");
    heading?.setAttribute("tabindex", "-1");
    heading?.focus();
  }, [screenKey]);

  useEffect(() => {
    let opened: ExperimentStore | null = null;
    let cancelled = false;
    ExperimentStore.open(api.mode).then(async (s) => {
      opened = s;
      if (cancelled) { s.close(); return; }
      const MIGRATED = "qcluster.experiments.v1.migrated";
      if (api.mode === "live" && !globalThis.localStorage?.getItem(MIGRATED)) {
        await migrateLegacy(s, loadExperiments());           // the pre-#76 list: fetched again if the server still has it
        try { globalThis.localStorage?.setItem(MIGRATED, "1"); } catch { /* private mode: migrate again next time, harmlessly */ }
      }
      setStore(s);
      setExperiments(await s.list());
    }, (error) => !cancelled && setStorageError(describeError(error)));
    return () => { cancelled = true; opened?.close(); };
  }, [api]);

  const refreshExperiments = useCallback(async () => { if (store) setExperiments(await store.list()); }, [store]);

  // Save finished experiments and acknowledge them, one at a time; resumes pending ones after a reload.
  const syncing = useRef(false);
  const lastTry = useRef(new Map<string, number>());
  const syncNow = useCallback(async (only?: string) => {
    if (!store || syncing.current) return;
    syncing.current = true;
    try {
      for (const entry of await store.list()) {
        if (only ? entry.comparison_id !== only : !needsSync(entry)) continue;
        // A failing entry is retried every 10 s on its own (Retry tries at once); a running one every poll.
        const tried = lastTry.current.get(entry.comparison_id) ?? 0;
        if (!only && entry.last_error && Date.now() - tried < 10_000) continue;
        lastTry.current.set(entry.comparison_id, Date.now());
        await syncExperiment(api, store, entry);
      }
      setExperiments(await store.list());
    } catch {
      // The database was closed (the app is going away) or vanished: the next start resumes from what is stored.
    } finally {
      syncing.current = false;
    }
  }, [api, store]);
  const pending = experiments.some(needsSync);
  useEffect(() => {
    if (!pending) return;
    const timer = setInterval(() => void syncNow(), Math.max(pollIntervalMs, 5));
    void syncNow();
    return () => clearInterval(timer);
  }, [pending, syncNow, pollIntervalMs]);
  const retrySync = (comparisonId: string) => {
    if (!store) return;
    const entry = experiments.find((e) => e.comparison_id === comparisonId);
    void store.update(comparisonId, { last_error: null, ...(entry?.receipt === "failed" ? { receipt: "pending" as const } : {}) })
      .then(refreshExperiments).then(() => syncNow(comparisonId));
  };

  useEffect(() => {
    api.getCapabilities().then(setCapabilities, () => setCapabilities(null));
    api.listDatasets().then(
      (data) => setDatasets({ status: "ready", data }),
      (error) => setDatasets({ status: "error", message: describeError(error) }),
    );
  }, [api]);

  useEffect(() => {
    let cancelled = false;
    setValidation({ status: "loading" });
    setForm(null);
    api.validateDataset(datasetId).then(
      (data) => {
        if (cancelled) return;
        setValidation({ status: "ready", data });
        keyRef.current = null;   // a replaced form is a new request
        setWizard((w) => ({ ...w, confirmed: {} }));   // a new dataset is configured from the start
        if (data.valid) setForm(defaultForm(data.features.map((f) => f.name), datasetId, runDefaults.current));
      },
      (error) => !cancelled && setValidation({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, datasetId, attempt]);

  const validated = validation.status === "ready" ? validation.data : null;
  const allFeatures = useMemo(() => validated?.features.map((f) => f.name) ?? [], [validated]);
  const referenceColumn = validated?.reference?.name;
  const errors = useMemo(
    () => (form ? validateForm(form, allFeatures, capabilities, referenceColumn,
      validated?.checks?.zero_variance_features, validated?.n_rows) : {}),
    [form, allFeatures, capabilities, referenceColumn, validated]);
  const request = form && wizard.current === "review" && !Object.keys(errors).length
    ? serializeForm(form, allFeatures, capabilities) : null;
  const changeForm = (next: FormState) => {
    keyRef.current = null;          // a changed request needs a new idempotency key
    setSubmitError(null);
    setForm(next);
  };

  const go = (target: View) => { setView(target); setMenuOpen(false); };
  /** The sidebar's Experiment history returns to the list, on the tab last used. */
  const goNav = (target: View) => {
    if (target === "history") {
      setHistoryView((v) => (v.kind === "list" ? v
        : { kind: "list", tab: v.kind === "runs" ? "runs" : v.kind === "study" ? "studies" : "experiments" }));
    }
    go(target);
  };
  const openStage = (stage: Stage) => { setWizard((w) => ({ ...w, current: stage })); go("pipeline"); };
  /** Continue: confirm this stage against everything upstream of it, then open the next. */
  const confirmAndNext = (stage: Stage) => {
    if (!form) return;
    const next = STAGES[STAGES.indexOf(stage) + 1];
    setWizard((w) => ({ ...w, current: next, confirmed: { ...w.confirmed, [stage]: upstreamFingerprint(stage, form) } }));
  };
  const back = (stage: Stage) => setWizard((w) => ({ ...w, current: STAGES[Math.max(0, STAGES.indexOf(stage) - 1)] }));

  const startOver = () => {
    if (validated?.valid) setForm(defaultForm(allFeatures, datasetId, runDefaults.current));
    keyRef.current = null;
    setSubmitError(null);
    setComparisonId(null);
    setWizard(freshWizard());
  };

  const submit = async () => {
    if (!form || !request || inFlight.current) return;     // a double click cannot submit twice
    inFlight.current = true;
    setSubmitting(true);
    setSubmitError(null);
    keyRef.current ??= newKey();               // retries of the same request reuse the key
    try {
      const response = await api.submitRuns(request, keyRef.current);
      keyRef.current = null;
      // Kept as a pending job reference first, so closing the tab never loses it (#76).
      const entry = newEntry({ comparison_id: response.comparison_id, submitted_at: new Date().toISOString(), mode: api.mode,
                               summary: summaryItems(form, validated).map(([, label, value]) => [label, value]),
                               run_count: response.runs.length, job_token: response.job_token ?? null });
      if (store) {
        await store.put(entry).catch((error) => setStorageError(describeError(error)));
        await refreshExperiments();
      }
      setComparisonId(response.comparison_id);
      setWizard((w) => ({ ...w, current: "results", submitted: configFingerprint(form),
        confirmed: { ...w.confirmed, review: upstreamFingerprint("review", form) } }));
    } catch (error) {
      if (error instanceof ApiError) keyRef.current = null;
      setSubmitError(describeError(error));
    } finally {
      inFlight.current = false;
      setSubmitting(false);
    }
  };

  // #83: ZNE diagnostics, saved in the browser like any experiment.
  const zneOption = capabilities?.options.find((o) => o.area === "execution" && o.id === "zne");
  const zneLimits = zneOption?.limits as unknown as ZneLimits | undefined;
  const submitDiagnostic = async (request: ZneRequest) => {
    const identity = `${request.source_run_id}:${request.repeats}:${request.source_bundle?.sha256 ?? "server"}`;
    const key = diagnosticKeys.current.get(identity) ?? newKey();
    diagnosticKeys.current.set(identity, key);
    try {
      const response = await api.submitZne(request, key);
      diagnosticKeys.current.delete(identity);
      return response;
    } catch (error) {
      // A transport failure may lose the response after the backend queued the job. Retrying keeps the same key.
      if (error instanceof ApiError && error.status < 500) diagnosticKeys.current.delete(identity);
      throw error;
    }
  };
  const diagnostics: DiagnosticsApi = {
    limits: zneOption?.status === "supported" && zneLimits?.n_samples && zneLimits.repeats && zneLimits.scales?.length
      ? zneLimits : null,
    gateNoiseDescription: capabilities?.options.find((o) => o.area === "execution" && o.id === "gate_noise")?.reason,
    start: async (sourceRunId, repeats) => {
      let response;
      try {
        response = await submitDiagnostic({ source_run_id: sourceRunId, repeats });
      } catch (error) {
        // The server no longer has the source run: send the copy saved in this browser, if there is one.
        const missing = error instanceof ApiError && ["source_removed", "run_not_found"].includes(error.body.code);
        const local = missing && store ? await store.bundleWithRun(sourceRunId) : null;
        if (!local) {
          if (missing) throw new Error("The server no longer holds this source run and this browser has no saved copy.");
          throw error;
        }
        response = await submitDiagnostic({ source_run_id: sourceRunId, repeats, source_bundle: local });
      }
      if (!response.diagnostic_id) throw new Error("The server did not return a diagnostic ID.");
      if (store) {
        try {
          await store.put(newEntry({ comparison_id: response.comparison_id, mode: api.mode, submitted_at: new Date().toISOString(),
            summary: [["Diagnostic", `ZNE of run ${sourceRunId.slice(4, 12)}`], ["Repeats", String(repeats)]],
            run_count: response.runs.length, diagnostic_id: response.diagnostic_id, job_token: response.job_token ?? null }));
          await refreshExperiments();
        } catch (error) {
          setStorageError(describeError(error));
        }
      }
      return { diagnostic_id: response.diagnostic_id, comparison_id: response.comparison_id };
    },
    renderResult: ({ comparison_id, diagnostic_id }) => renderExperiment(comparison_id, { diagnosticId: diagnostic_id }),
    openSource: async (sourceRunId, comparisonId) => {
      const local = await store?.bundleWithRun(sourceRunId).catch(() => null);
      const savedComparisonId = local ? (JSON.parse(local.text) as { comparison_id: string }).comparison_id : undefined;
      setHistoryView({ kind: "runs", runIds: [sourceRunId], sourceOf: comparisonId, savedComparisonId });
      go("history");
    },
  };

  const openExperiment = useCallback((entry: StoredExperiment) => { setHistoryView({ kind: "experiment", comparisonId: entry.comparison_id }); go("history"); }, []);
  const renderExperiment = (id: string, extra: StoredResultsOptions = {}) => (
    <StoredResults api={api} store={store} entry={experiments.find((e) => e.comparison_id === id)} comparisonId={id}
      storageError={storageError} pollIntervalMs={pollIntervalMs} onRetry={() => retrySync(id)} onExport={() => historyActions.onExport(id)} {...extra} />
  );
  const download = (name: string, text: string) => {
    const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    const link = Object.assign(document.createElement("a"), { href: url, download: name });
    link.click();
    URL.revokeObjectURL(url);
  };
  const historyActions = {
    onExport: async (id: string) => {
      if (!store) throw new Error("Browser storage is unavailable.");
      download(`qcluster-experiment-${id}.json`, await store.exportExperiment(id));
    },
    onDelete: async (id: string) => {
      if (!store) throw new Error("Browser storage is unavailable.");
      await store.remove(id);
      await refreshExperiments();
    },
    onImport: async (file: File) => {
      if (!store) throw new Error("Browser storage is unavailable.");
      const result = await store.importExperiment(await file.text(), file.name);
      await refreshExperiments();
      return result.status === "imported" ? `Imported ${file.name}.` : `${file.name} is already in this browser; nothing changed.`;
    },
  };
  const devToggle = api.mode === "fixture" && import.meta.env.DEV;
  const stage = wizard.current;

  const sidebar = (
    <>
      <nav aria-label="Main" className="space-y-0.5 p-2">
        {NAV.map((item) => (
          <button key={item.id} type="button" aria-current={view === item.id ? "page" : undefined} onClick={() => goNav(item.id)}
            className={cn("press flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm",
              view === item.id ? "bg-secondary font-medium text-secondary-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground")}>
            <item.icon className="size-4" aria-hidden="true" /><span>{item.label}</span>
          </button>
        ))}
      </nav>
      {experiments.length > 0 && (
        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-4">
          <div className="px-3 pb-1.5 pt-3 text-xs font-medium uppercase tracking-wide text-muted-foreground">Recent experiments</div>
          <ul className="space-y-0.5" aria-label="Recent experiments">
            {experiments.slice(0, 6).map((entry) => (
              <li key={entry.comparison_id}>
                <button type="button" onClick={() => openExperiment(entry)}
                  className="press w-full rounded-md px-3 py-1.5 text-left hover:bg-muted">
                  <span className="block text-sm font-medium">{entry.diagnostic_id ? "ZNE diagnostic" : `${entry.run_count} run${entry.run_count === 1 ? "" : "s"}`} · {new Date(entry.submitted_at).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}</span>
                  <span className="block truncate text-xs text-muted-foreground">{entry.summary.find(([label]) => label === (entry.diagnostic_id ? "Diagnostic" : "Clustering"))?.[1]}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  );

  const brand = (
    <div className="flex h-14 shrink-0 items-center gap-2 border-b px-4">
      <span className="grid size-7 place-items-center rounded-md bg-primary text-primary-foreground"><Atom className="size-4" aria-hidden="true" /></span>
      <span className="font-semibold">QCluster Lab</span>
    </div>
  );

  const title = view === "pipeline" ? `New experiment · ${STAGE_LABELS[stage]}` : view === "history" ? "Experiment history" : "Settings";
  const dataBlockers = [
    ...(validation.status !== "ready" ? ["the dataset has not been validated yet."] : validation.data.valid ? [] : ["the dataset failed validation."]),
    ...errorsFor("data", errors),
  ];

  return (
    <SettingsContext.Provider value={settings}>
    <DiagnosticsContext.Provider value={diagnostics}>
    <div className="flex min-h-dvh">
      <a href="#main" className="absolute -top-12 left-2 z-50 rounded-md bg-card px-3 py-2 shadow focus:top-2">Skip to main content</a>
      <aside className="sticky top-0 hidden h-dvh w-60 shrink-0 flex-col border-r bg-card md:flex" aria-label="Sidebar">
        {brand}
        {sidebar}
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b bg-card/90 px-4 backdrop-blur md:px-6">
          <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
            <SheetTrigger asChild>
              <button type="button" className="press -ml-1 grid size-9 place-items-center rounded-md hover:bg-muted md:hidden" aria-label="Open menu">
                <Menu className="size-5" aria-hidden="true" />
              </button>
            </SheetTrigger>
            <SheetContent side="left" className="flex w-72 flex-col gap-0 p-0">
              <SheetTitle className="sr-only">Menu</SheetTitle>
              <SheetDescription className="sr-only">Main navigation and recent experiments</SheetDescription>
              {brand}
              {sidebar}
            </SheetContent>
          </Sheet>
          <h1 className="min-w-0 truncate text-sm font-medium">{title}</h1>
          <div className="ml-auto flex shrink-0 items-center gap-2">
            <ModeIndicator mode={api.mode} />
            {capabilities?.execution.hardware === false && <SimulationIndicator />}
          </div>
        </header>

        <main id="main" ref={mainRef} className={cn("mx-auto w-full max-w-7xl flex-1 space-y-5 p-4 md:p-6", devToggle && "pb-20")}>
          {view === "pipeline" && (
            <>
              <Stepper form={form} errors={errors} wizard={wizard} finished={wizard.submitted !== null} onOpen={openStage} />
              <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_17rem]">
                <div className="min-w-0 space-y-5">
                  {stage === "data" && (
                    form && validated ? (
                      <StageFrame stage="data" form={form} validation={validated} wizard={wizard} errors={errors}
                        continueBlockers={dataBlockers} onContinue={() => confirmAndNext("data")} continueLabel="Continue to preprocessing">
                        <DatasetScreen datasets={datasets} capabilities={capabilities} selected={datasetId} validation={validation}
                          onSelect={setDatasetId} onRetry={() => setAttempt((n) => n + 1)} />
                        <FeatureSelection validation={validated} capabilities={capabilities} form={form} errors={errors} onChange={changeForm} />
                      </StageFrame>
                    ) : (
                      <>
                        <DatasetScreen datasets={datasets} capabilities={capabilities} selected={datasetId} validation={validation}
                          onSelect={setDatasetId} onRetry={() => setAttempt((n) => n + 1)} />
                        <div className="flex flex-wrap items-center justify-end gap-3">
                          <p id="continue-blocked" className="reason text-sm text-muted-foreground">Continue is disabled: {dataBlockers[0]}</p>
                          <Button className="press" disabled aria-describedby="continue-blocked">Continue to preprocessing</Button>
                        </div>
                      </>
                    )
                  )}
                  {stage === "preprocessing" && form && validated && (
                    <StageFrame stage="preprocessing" form={form} validation={validated} wizard={wizard} errors={errors}
                      continueBlockers={errorsFor("preprocessing", errors)} onBack={() => back("preprocessing")}
                      onContinue={() => confirmAndNext("preprocessing")} continueLabel="Continue to representation">
                      <ScalingStage validation={validated} capabilities={capabilities} form={form} errors={errors} onChange={changeForm} />
                    </StageFrame>
                  )}
                  {stage === "representation" && form && validated && (
                    <StageFrame stage="representation" form={form} validation={validated} wizard={wizard} errors={errors}
                      continueBlockers={errorsFor("representation", errors)} onBack={() => back("representation")}
                      onContinue={() => confirmAndNext("representation")} continueLabel="Continue to clustering">
                      <RepresentationStage validation={validated} capabilities={capabilities} form={form} errors={errors} onChange={changeForm} />
                    </StageFrame>
                  )}
                  {stage === "clustering" && form && validated && (
                    <StageFrame stage="clustering" form={form} validation={validated} wizard={wizard} errors={errors}
                      continueBlockers={errorsFor("clustering", errors)} onBack={() => back("clustering")}
                      onContinue={() => confirmAndNext("clustering")} continueLabel="Continue to review">
                      <ExperimentScreen api={api} capabilities={capabilities} form={form} errors={errors} onChange={changeForm} />
                    </StageFrame>
                  )}
                  {stage === "review" && form && validated && (
                    <StageFrame stage="review" form={form} validation={validated} wizard={wizard} errors={{}} continueBlockers={[]}
                      onBack={() => back("review")}>
                      <ReviewStage form={form} validation={validated} errors={errors} wizard={wizard} request={request}
                        capabilities={capabilities} submitting={submitting} submitError={submitError} onChange={changeForm}
                        onSubmit={() => void submit()} onOpen={openStage} />
                    </StageFrame>
                  )}
                  {stage === "results" && comparisonId && (
                    <div className="flex flex-wrap items-center justify-end gap-2">
                      <Button variant="outline" className="press" onClick={() => openStage("review")}>
                        <Pencil className="size-4" aria-hidden="true" />Change settings and run again
                      </Button>
                      <Button className="press" onClick={startOver}><Plus className="size-4" aria-hidden="true" />Start a new experiment</Button>
                    </div>
                  )}
                  {stage === "results" && comparisonId && renderExperiment(comparisonId, {
                    changedSince: !!form && wizard.submitted !== configFingerprint(form), onEdit: () => openStage("review") })}
                </div>
                {form && (
                  <ExperimentSummary form={form} validation={validated} errors={errors} wizard={wizard} onOpen={openStage}
                    onStartOver={startOver} className="order-first xl:sticky xl:top-20 xl:order-none" />
                )}
              </div>
            </>
          )}
          {view === "history" && (
            <HistoryScreen api={api} experiments={experiments} storageError={storageError} view={historyView} onView={setHistoryView}
              pollIntervalMs={pollIntervalMs} onNewExperiment={() => go("pipeline")} renderExperiment={renderExperiment}
              actions={historyActions} />
          )}
          {view === "settings" && <SettingsScreen settings={settings} onChange={changeSettings} />}
        </main>
      </div>
      {devToggle && <DataToggle />}
    </div>
    </DiagnosticsContext.Provider>
    </SettingsContext.Provider>
  );
}
