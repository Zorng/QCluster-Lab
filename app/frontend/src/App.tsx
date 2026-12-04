import { useEffect, useMemo, useRef, useState } from "react";
import { Atom, Database, FlaskConical, Library, ListChecks, Menu, Settings as SettingsIcon, SlidersHorizontal, type LucideIcon } from "lucide-react";
import { createApiClient } from "./api";
import { ApiError, type ApiClient, type Capabilities, type DatasetSummary, type DatasetValidation, type RunSummaryRow, type StudyKind } from "./api/types";
import { FixtureBanner, StatusBadge } from "./components/common";
import { Badge } from "@/components/ui/badge";
import { Sheet, SheetContent, SheetDescription, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { cn } from "@/lib/utils";
import { METHOD_LABELS, humanReason } from "./state/format";
import { DataToggle } from "./components/DataToggle";
import { DatasetScreen } from "./screens/DatasetScreen";
import { ExperimentScreen } from "./screens/ExperimentScreen";
import { FeaturesScreen } from "./screens/FeaturesScreen";
import { ResultsScreen } from "./screens/ResultsScreen";
import { RunsScreen } from "./screens/RunsScreen";
import { SettingsScreen } from "./screens/SettingsScreen";
import { StudiesScreen, StudyDetailScreen } from "./screens/StudiesScreen";
import { SettingsContext, loadSettings, saveSettings, type Settings } from "./state/settings";
import { describeError } from "./state/format";
import { defaultForm, featuresStepValid, serializeForm, validateForm, type FormState } from "./state/form";
import type { Loadable } from "./state/loadable";

type Step = "dataset" | "features" | "experiment" | "runs" | "results" | "settings" | "studies" | "study";
const STEPS: { id: Exclude<Step, "results" | "settings" | "studies" | "study">; label: string; icon: LucideIcon }[] = [
  { id: "dataset", label: "Dataset", icon: Database },
  { id: "features", label: "Features", icon: SlidersHorizontal },
  { id: "experiment", label: "Experiment", icon: FlaskConical },
  { id: "runs", label: "Runs", icon: ListChecks },
];
const TITLES: Record<Step, string> = { dataset: "Dataset", features: "Features", experiment: "Experiment", runs: "Runs", results: "Results", settings: "Settings",
  studies: "Saved studies", study: "Saved study" };

function newKey(): string {
  return globalThis.crypto?.randomUUID?.() ?? `key-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function App({ api: injected, pollIntervalMs = 800 }: { api?: ApiClient; pollIntervalMs?: number }) {
  const api = useMemo(() => injected ?? createApiClient(), [injected]);
  const [step, setStep] = useState<Step>("dataset");
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [datasets, setDatasets] = useState<Loadable<DatasetSummary[]>>({ status: "loading" });
  const [datasetId, setDatasetId] = useState("wdbc");
  const [validation, setValidation] = useState<Loadable<DatasetValidation>>({ status: "idle" });
  const [attempt, setAttempt] = useState(0);
  const [form, setForm] = useState<FormState | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [comparisonId, setComparisonId] = useState<string | null>(null);
  const [resultIds, setResultIds] = useState<string[]>([]);
  const [recent, setRecent] = useState<RunSummaryRow[]>([]);
  const [menuOpen, setMenuOpen] = useState(false);
  const [openStudy, setOpenStudy] = useState<{ kind: StudyKind; id: string } | null>(null);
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
  const inFlight = useRef(false);
  const mainRef = useRef<HTMLElement>(null);
  const shownScreen = useRef<string | null>(null);

  // After a step change, move focus to the new screen's first heading (screen readers and keyboards
  // otherwise stay on the button that was pressed). Not on first load, so the page isn't scrolled.
  // Keyed on the screen actually shown, so StrictMode's double effect run cannot count as a change.
  useEffect(() => {
    const screen = `${step}:${resultIds.join(",")}:${openStudy?.id ?? ""}`;
    const first = shownScreen.current === null;
    if (shownScreen.current === screen) return;
    shownScreen.current = screen;
    if (first) return;
    const heading = mainRef.current?.querySelector<HTMLElement>("h2");
    heading?.setAttribute("tabindex", "-1");
    heading?.focus();
  }, [step, resultIds, openStudy]);

  useEffect(() => {
    api.getCapabilities().then(setCapabilities, () => setCapabilities(null));
    api.listDatasets().then(
      (data) => setDatasets({ status: "ready", data }),
      (error) => setDatasets({ status: "error", message: describeError(error) }),
    );
  }, [api]);

  // Recent runs for the sidebar: refreshed when the user reaches Runs or Results.
  useEffect(() => {
    let cancelled = false;
    api.listRuns().then((rows) => !cancelled && setRecent(rows.slice(0, 8)), () => undefined);
    return () => { cancelled = true; };
  }, [api, step === "runs" || step === "results"]);

  useEffect(() => {
    let cancelled = false;
    setValidation({ status: "loading" });
    setForm(null);
    api.validateDataset(datasetId).then(
      (data) => {
        if (cancelled) return;
        setValidation({ status: "ready", data });
        keyRef.current = null;   // a replaced form is a new request
        if (data.valid) setForm(defaultForm(data.features.map((f) => f.name), datasetId, runDefaults.current));
      },
      (error) => !cancelled && setValidation({ status: "error", message: describeError(error) }),
    );
    return () => { cancelled = true; };
  }, [api, datasetId, attempt]);

  const allFeatures = useMemo(
    () => (validation.status === "ready" ? validation.data.features.map((f) => f.name) : []), [validation]);
  const referenceColumn = validation.status === "ready" ? validation.data.reference?.name : undefined;
  const errors = useMemo(
    () => (form ? validateForm(form, allFeatures, capabilities, referenceColumn) : {}),
    [form, allFeatures, capabilities, referenceColumn]);
  const changeForm = (next: FormState) => {
    keyRef.current = null;          // a changed request needs a new idempotency key
    setSubmitError(null);
    setForm(next);
  };

  const submit = async () => {
    if (!form || inFlight.current) return;     // a double click cannot submit twice
    inFlight.current = true;
    setSubmitting(true);
    setSubmitError(null);
    keyRef.current ??= newKey();               // retries of the same request reuse the key
    try {
      const response = await api.submitRuns(serializeForm(form, allFeatures), keyRef.current);
      keyRef.current = null;
      setComparisonId(response.comparison_id);
      setStep("runs");
    } catch (error) {
      if (error instanceof ApiError) keyRef.current = null;
      setSubmitError(describeError(error));
    } finally {
      inFlight.current = false;
      setSubmitting(false);
    }
  };

  const available = (target: Step) =>
    target === "dataset" || target === "runs" ||
    (form !== null && (target === "features" || (target === "experiment" && featuresStepValid(errors))));

  const go = (target: Step) => { setStep(target); setMenuOpen(false); };
  const openRuns = (ids: string[]) => { setResultIds(ids); go("results"); };
  const devToggle = api.mode === "fixture" && import.meta.env.DEV;

  const sidebar = (
    <>
      <nav aria-label="Workflow" className="space-y-0.5 p-2">
        <ol className="space-y-0.5">
          {STEPS.map((s, i) => {
            const current = step === s.id || (s.id === "runs" && step === "results");
            return (
              <li key={s.id}>
                <button type="button" aria-current={current ? "step" : undefined} disabled={!available(s.id)} onClick={() => go(s.id)}
                  className={cn("press flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm disabled:cursor-not-allowed disabled:opacity-45",
                    current ? "bg-secondary font-medium text-secondary-foreground" : "text-muted-foreground enabled:hover:bg-muted enabled:hover:text-foreground")}>
                  <s.icon className="size-4" aria-hidden="true" />
                  <span>{s.label}</span>
                  <span className="ml-auto text-xs tabular text-muted-foreground" aria-hidden="true">{i + 1}</span>
                </button>
              </li>
            );
          })}
        </ol>
        <button type="button" aria-current={step === "studies" || step === "study" ? "page" : undefined} onClick={() => go("studies")}
          className={cn("press mt-2 flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm",
            step === "studies" || step === "study" ? "bg-secondary font-medium text-secondary-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground")}>
          <Library className="size-4" aria-hidden="true" /><span>Saved studies</span>
        </button>
        <button type="button" aria-current={step === "settings" ? "page" : undefined} onClick={() => go("settings")}
          className={cn("press mt-2 flex w-full items-center gap-2.5 rounded-md px-3 py-2 text-left text-sm",
            step === "settings" ? "bg-secondary font-medium text-secondary-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground")}>
          <SettingsIcon className="size-4" aria-hidden="true" /><span>Settings</span>
        </button>
      </nav>
      {recent.length > 0 && (
        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-4">
          <div className="px-3 pb-1.5 pt-3 text-xs font-medium uppercase tracking-wide text-muted-foreground">Recent runs</div>
          <ul className="space-y-0.5" aria-label="Recent runs">
            {recent.map((row) => (
              <li key={row.run_id}>
                <button type="button" onClick={() => openRuns([row.run_id])} aria-current={step === "results" && resultIds.length === 1 && resultIds[0] === row.run_id ? "page" : undefined}
                  className="press w-full rounded-md px-3 py-1.5 text-left hover:bg-muted aria-[current=page]:bg-secondary">
                  <span className="block text-sm font-medium">{METHOD_LABELS[row.method] ?? humanReason(row.method)}</span>
                  <span className="mt-0.5 flex items-center justify-between gap-2">
                    <span className="truncate font-mono text-xs text-muted-foreground" title={row.run_id}>{row.run_id.slice(4, 14)}</span>
                    <span className="shrink-0 scale-90"><StatusBadge state={row.status} valid={row.valid} /></span>
                  </span>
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

  return (
    <SettingsContext.Provider value={settings}>
    <div className="flex min-h-dvh">
      <a href="#main" className="absolute -top-12 left-2 z-50 rounded-md bg-card px-3 py-2 shadow focus:top-2">Skip to main content</a>
      <aside className="sticky top-0 hidden h-dvh w-64 shrink-0 flex-col border-r bg-card md:flex" aria-label="Sidebar">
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
              <SheetDescription className="sr-only">Workflow steps and recent runs</SheetDescription>
              {brand}
              {sidebar}
            </SheetContent>
          </Sheet>
          <h1 className="min-w-0 truncate text-sm text-muted-foreground">
            <span className="md:hidden">QCluster Lab · </span><span className="font-medium text-foreground">{TITLES[step]}</span>
          </h1>
          <div className="ml-auto flex shrink-0 items-center gap-2">
            {api.mode === "fixture"
              ? <Badge variant="outline" className="hidden border-highlight/40 bg-accent text-accent-foreground sm:inline-flex">Fixture mode</Badge>
              : <Badge variant="outline" className="hidden border-success/40 bg-success/10 text-success sm:inline-flex">Live API</Badge>}
            {capabilities?.execution.hardware === false && <Badge variant="secondary">Simulation only</Badge>}
          </div>
        </header>

        <main id="main" ref={mainRef} className={cn("mx-auto w-full max-w-6xl flex-1 space-y-5 p-4 md:p-6", devToggle && "pb-20")}>
          <FixtureBanner mode={api.mode} />
          {step === "dataset" && (
            <DatasetScreen datasets={datasets} capabilities={capabilities} selected={datasetId} validation={validation}
              onSelect={setDatasetId} onRetry={() => setAttempt((n) => n + 1)} onContinue={() => go("features")} />
          )}
          {step === "features" && form && validation.status === "ready" && (
            <FeaturesScreen validation={validation.data} capabilities={capabilities} form={form} errors={errors}
              onChange={changeForm} onContinue={() => go("experiment")} />
          )}
          {step === "experiment" && form && (
            <ExperimentScreen api={api} capabilities={capabilities} form={form} errors={errors} submitting={submitting}
              submitError={submitError} onChange={changeForm} onSubmit={() => void submit()} />
          )}
          {step === "runs" && (
            <RunsScreen api={api} comparisonId={comparisonId} pollIntervalMs={pollIntervalMs} onOpen={openRuns}
              onNewExperiment={form ? () => go("experiment") : undefined} />
          )}
          {step === "results" && (
            <ResultsScreen api={api} runIds={resultIds} onBack={() => go("runs")} onOpen={(ids) => setResultIds(ids)} />
          )}
          {step === "settings" && <SettingsScreen settings={settings} onChange={changeSettings} />}
          {step === "studies" && <StudiesScreen api={api} onOpen={(kind, id) => { setOpenStudy({ kind, id }); go("study"); }} />}
          {step === "study" && openStudy && (
            <StudyDetailScreen api={api} kind={openStudy.kind} studyId={openStudy.id} onBack={() => go("studies")} />
          )}
        </main>
      </div>
      {devToggle && <DataToggle />}
    </div>
    </SettingsContext.Provider>
  );
}
