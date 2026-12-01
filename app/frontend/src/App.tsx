import { useEffect, useMemo, useRef, useState } from "react";
import { createApiClient } from "./api";
import { ApiError, type ApiClient, type Capabilities, type DatasetSummary, type DatasetValidation } from "./api/types";
import { FixtureBanner } from "./components/common";
import { DataToggle } from "./components/DataToggle";
import { DatasetScreen } from "./screens/DatasetScreen";
import { ExperimentScreen } from "./screens/ExperimentScreen";
import { FeaturesScreen } from "./screens/FeaturesScreen";
import { ResultsScreen } from "./screens/ResultsScreen";
import { RunsScreen } from "./screens/RunsScreen";
import { describeError } from "./state/format";
import { defaultForm, featuresStepValid, serializeForm, validateForm, type FormState } from "./state/form";
import type { Loadable } from "./state/loadable";

type Step = "dataset" | "features" | "experiment" | "runs" | "results";
const STEPS: { id: Exclude<Step, "results">; label: string }[] = [
  { id: "dataset", label: "① Dataset" },
  { id: "features", label: "② Features" },
  { id: "experiment", label: "③ Experiment" },
  { id: "runs", label: "④ Runs" },
];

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
  const keyRef = useRef<string | null>(null);
  const inFlight = useRef(false);
  const mainRef = useRef<HTMLElement>(null);
  const firstRender = useRef(true);

  // After a step change, move focus to the new screen's first heading (screen readers and keyboards
  // otherwise stay on the button that was pressed). Not on first load, so the page isn't scrolled.
  useEffect(() => {
    if (firstRender.current) { firstRender.current = false; return; }
    const heading = mainRef.current?.querySelector<HTMLElement>("h2");
    heading?.setAttribute("tabindex", "-1");
    heading?.focus();
  }, [step, resultIds]);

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
        if (data.valid) setForm(defaultForm(data.features.map((f) => f.name), datasetId));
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

  return (
    <div className={`app${api.mode === "fixture" && import.meta.env.DEV ? " with-dev-toggle" : ""}`}>
      <a className="skip-link" href="#main">Skip to main content</a>
      <header>
        <h1>QCluster Lab</h1>
        <span className="mode">{capabilities?.execution.hardware === false ? "Simulation only" : ""}</span>
      </header>
      <FixtureBanner mode={api.mode} />
      <nav aria-label="Workflow">
        <ol>
          {STEPS.map((s) => (
            <li key={s.id}>
              <button type="button" aria-current={step === s.id ? "step" : undefined} disabled={!available(s.id)}
                onClick={() => setStep(s.id)}>
                {s.label}
              </button>
            </li>
          ))}
        </ol>
      </nav>
      <main id="main" ref={mainRef}>
        {step === "dataset" && (
          <DatasetScreen datasets={datasets} capabilities={capabilities} selected={datasetId} validation={validation}
            onSelect={setDatasetId} onRetry={() => setAttempt((n) => n + 1)} onContinue={() => setStep("features")} />
        )}
        {step === "features" && form && validation.status === "ready" && (
          <FeaturesScreen validation={validation.data} capabilities={capabilities} form={form} errors={errors}
            onChange={changeForm} onContinue={() => setStep("experiment")} />
        )}
        {step === "experiment" && form && (
          <ExperimentScreen capabilities={capabilities} form={form} errors={errors} submitting={submitting}
            submitError={submitError} onChange={changeForm} onSubmit={() => void submit()} />
        )}
        {step === "runs" && (
          <RunsScreen api={api} comparisonId={comparisonId} pollIntervalMs={pollIntervalMs}
            onOpen={(ids) => { setResultIds(ids); setStep("results"); }}
            onNewExperiment={form ? () => setStep("experiment") : undefined} />
        )}
        {step === "results" && (
          <ResultsScreen api={api} runIds={resultIds} onBack={() => setStep("runs")}
            onOpen={(ids) => setResultIds(ids)} />
        )}
      </main>
      {api.mode === "fixture" && <DataToggle />}
    </div>
  );
}
