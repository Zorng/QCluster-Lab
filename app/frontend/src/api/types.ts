// Shapes from docs/application_contract.md (Issue #24). Run records are the unchanged
// v1 records from the Python runner, so only the fields the UI reads are typed here.

/** supported: the API runs it. study_only: a saved notebook study, never run by the API (#65).
 * saved_results: a study kind (area "study") whose saved results can be viewed. planned: not built yet. */
export type CapabilityStatus = "supported" | "study_only" | "saved_results" | "planned" | "demonstration_only";

export interface Capability {
  area: string;
  id: string;
  status: CapabilityStatus;
  reason?: string;
  limits?: Record<string, { min?: number; max?: number; allowed?: number[]; all?: number }>;
  optimizers?: string[];
  /** Server-owned measured PCA settings. */
  preset?: QuantumPcaPreset;
}

export interface ZneLimits {
  n_samples: { min: number; max: number };
  max_gates_per_circuit: number;
  repeats: { min: number; max: number; default: number };
  total_shots_per_repeat: number;
  scales: number[];
}

export interface QuantumPcaPreset {
  preset: string;
  dataset: string;
  scaling: string;
  components: number[];
  phase_bits: number;
  discovery_shots: number;
  tomography_shots_per_basis: number;
  tomography_settings: number | null;
  fit_population: string;
}

/** The fit a quantum-assisted PCA run reused (#71); its cost is charged here, never in the run. */
export interface RepresentationFit {
  available: boolean;
  representation_id: string;
  reason: string | null;
  branch?: "quantum" | "classical";
  status?: string;
  components?: number;
  quantum_seed?: number | null;
  preset?: string;
  fit_population?: { n_samples: number; n_features: number; scaling: string; labels_used: boolean };
  feature_order?: string[];
  feature_panel?: {
    effective_feature_count: number;
    dropped_feature_names: string[];
    feature_register_qubits: number;
    phase_estimation_qubits: number;
    planned_tomography_settings: number;
    planned_total_shots: number;
  };
  settings?: Record<string, number>;
  resources?: { discovery_shots: number | null; tomography_shots: number | null; tomography_settings: number | null;
    tomography_accepted_shots: number | null; target_basis_states?: number | null };
  timing?: Record<string, number>;
  fit_input_sha256?: string | null;
  created_at?: string | null;
  /** Fraction of the scaled population's variance inside the fitted subspace (#78). */
  captured_variance?: number | null;
  /** One branch of a classical-versus-quantum comparison (#78). */
  paired?: boolean;
}

/** #78: the two fits of a paired submission, compared once by the server (basis-invariant measures). */
export interface RepresentationComparison {
  available: boolean;
  reason: string | null;
  agreement: { components: number; subspace_agreement: number; principal_angles_radians: number[]; projector_distance: number } | null;
  branches: { classical: RepresentationFit; quantum: RepresentationFit };
  population: { n_samples: number | null; n_features: number; scaling: string | null; labels_used: boolean | null };
  same_fit_input: boolean | null;
}

export interface Capabilities {
  api_version: number;
  execution: { mode: string; hardware: boolean; device: string };
  options: Capability[];
  missing_data_policy: string;
  n_clusters: number[];
  limits: { n_samples: { min: number; max: number } };
}

export interface DatasetSummary {
  dataset_id: string;
  name: string;
  license: string;
  n_rows: number | null;
  demo?: string;
}

export interface ValidationProblem {
  row: number | null;
  column: string | null;
  code: string;
  message: string;
}

export interface DatasetValidation {
  dataset_id: string;
  valid: boolean;
  source: { name: string; license: string; sha256: string | null; checksum_matches_documented: boolean };
  n_rows: number | null;
  id_field: string | null;
  features: { name: string; group: string }[];
  reference: { name: string; role: string; counts: Record<string, number> } | null;
  checks: {
    unique_ids: boolean;
    missing_values: number;
    nonfinite_values: number;
    duplicate_feature_rows: number;
    zero_variance_features: string[];
  } | null;
  problems: ValidationProblem[];
}

export type MethodId = "kmeans" | "spectral" | "qaoa";

/** QAOA execution conditions from #49. Noise uses the server's declared rates and calibration. */
export type NoiseCondition = "ideal" | "gate" | "readout" | "gate_and_readout";
export const NOISE_CONDITIONS: NoiseCondition[] = ["ideal", "gate", "readout", "gate_and_readout"];

export interface MethodRequest {
  method: MethodId;
  config?: Record<string, unknown>;
  graph?: Record<string, unknown>;
  optimizer?: Record<string, unknown>;
  budget?: Record<string, unknown>;
  initial_parameters?: number[];
  /** Frozen angles (γ₀, β₀, …); required when `noise` is set. */
  parameters?: number[];
  /** QAOA only: which noise models to apply (null = ideal). */
  noise?: { gate: boolean; readout: boolean } | null;
  /** Run whose optimized angles were frozen, for provenance. */
  parameter_source_run_id?: string | null;
}

export interface SubmitRequest {
  dataset_id: string;
  subset: { n_samples: number; seed: number };
  features?: string[];
  preprocessing: {
    scaling: "zscore" | "range"; pca_components: number | null;
    /** #71: "quantum" fits measured PCA on all rows through the server's bounded preset. */
    pca_method?: "classical" | "quantum" | "compare";
    quantum_pca?: { preset: string; seed: number };
  };
  methods: MethodRequest[];
  evaluation: { metrics: string[]; space: string };
}

export type JobState = "queued" | "running" | "completed" | "failed" | "lost";

export interface SubmittedRun {
  method: string;
  run_id: string;
  state: JobState;
}

export interface SubmitResponse {
  comparison_id: string;
  runs: SubmittedRun[];
  /** #77: the credential for this submission's result bundle and receipt (absent from older servers). */
  job_token?: string;
  /** #83: set when the submission is a ZNE diagnostic. */
  diagnostic_id?: string;
  source_run_id?: string;
}

// ---- Frozen-parameter ZNE diagnostics (#83) --------------------------------------------------------
export interface ZneRequest {
  source_run_id: string;
  repeats?: number;
  /** The browser's saved bundle, when the server no longer holds the source run. */
  source_bundle?: { text: string; sha256: string };
}

export interface ZneSummaryRow {
  method: "Unmitigated" | "ZNE";
  completed: number; incomplete: number; paired: number; shots: number;
  bias: number | null; variance: number | null; mae: number | null; rmse: number | null;
}

export interface ZneStage {
  condition: "exact_ideal" | "noisy"; scale: number; planned_gates: number; backend: string; gates: Record<string, number> | null;
  depolarizing_channels: number | null; seconds: number | null; circuit_execution_attempts: number; circuit_executions: number;
  status: string; reason: string | null; expectation: number | null;
}

export interface ZneSample { method: string; scale: number; child_seed: number; planned_shots: number; shots: number; estimate: number | null; status: string; reason: string | null; seconds: number }

export interface ZneRecord {
  kind: "qaoa_zne_diagnostic";
  schema_version: number;
  diagnostic_id: string;
  source_run_id: string;
  status: "completed" | "partial" | "failed";
  failure_reason: string | null;
  sample_ids: string[];
  configuration: {
    seeds: number[]; total_shots: number; max_gates_per_circuit: number; depth: number; frozen_parameters: number[];
    parameter_names: string[]; scales: number[]; intercept_weights: number[]; fit: string;
    parameter_source: Record<string, unknown> & { kind?: string; run_id?: string };
    noise: Record<string, unknown>;
  };
  resources: { diagnostic: { circuit_executions: number; shots: number }; circuit_execution_attempts: number };
  timing: { boundary: string; setup_seconds: number; diagnostic_seconds: number };
  outputs: {
    exact_ideal_expectation: number | null; circuit_stages: ZneStage[];
    repeats: { seed: number; samples: ZneSample[]; unmitigated: number | null; zne: number | null; zne_reason: string | null }[];
    summary: ZneSummaryRow[];
  };
  reconstruction_check: { checked: boolean; passed: boolean | null; source_ideal_expectation: number | null;
    rebuilt_ideal_expectation: number | null; absolute_difference: number | null; tolerance: number };
  feasibility: { qubits: number; gates_per_scale: Record<string, number>; max_qubits: number; max_gates_per_circuit: number };
  noise_model: { gate: Record<string, number>; readout: null; source: string };
}

export interface Diagnostic extends RunStatus {
  diagnostic_id: string;
  source_run_id: string;
  record: ZneRecord | null;
}

export interface BundleDiagnostic {
  diagnostic_id: string;
  source_run_id: string;
  state: JobState;
  error: string | null;
  submitted_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  record: ZneRecord | null;
}

// ---- Result bundles and receipts (#76, #77) -------------------------------------------------------
export const BUNDLE_EXPORTS = ["record.csv", "summary.csv", "input_features.csv"] as const;

export interface BundleRun {
  run_id: string;
  method: string;
  noise: NoiseCondition | null;
  optimizer: string | null;
  representation?: string | null;
  state: JobState;
  error: string | null;
  submitted_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  /** Exactly GET /runs/{run_id}; null when the run ended without a record (failed early, or lost). */
  envelope: RunEnvelope | null;
  exports: Partial<Record<(typeof BUNDLE_EXPORTS)[number], string>>;
}

export interface ResultBundle {
  kind: "qcluster_result_bundle";
  bundle_version: 1;
  api_version: string;
  comparison_id: string;
  submitted_at: string | null;
  finished_at: string | null;
  complete: boolean;
  runs: BundleRun[];
  /** Full representation fit records by ID (representation_fit.json). */
  fits: Record<string, unknown>;
  /** Fixture mode: replayed example records, not computed for this submission. */
  demonstration?: boolean;
  /** #78: the paired fits compared, when the submission was a PCA comparison. */
  representation_comparison?: RepresentationComparison;
  /** #83: ZNE diagnostics of this submission (then `runs` may be empty). */
  diagnostics?: BundleDiagnostic[];
  /** Assembled by the browser from public endpoints (entries saved before #76), not a server bundle. */
  assembled_by_browser?: boolean;
}

export interface DownloadedBundle {
  text: string;
  /** X-Bundle-SHA256 as the server sent it; null when missing. */
  sha256: string | null;
}

export interface Receipt {
  comparison_id: string;
  received_at: string;
  bundle_sha256: string;
  duplicate: boolean;
  cleanup: { enabled: boolean; eligible: boolean };
}

export interface RunStatus {
  run_id: string;
  comparison_id: string | null;
  method: string;
  /** QAOA only: the execution condition the run was submitted with (#49); null otherwise. */
  noise?: NoiseCondition | null;
  /** QAOA only: the optimizer that trained the run; null for fixed angles and other methods. */
  optimizer?: string | null;
  /** #83 diagnostics: the run being diagnosed. */
  source_run_id?: string | null;
  /** #78 paired runs: which PCA branch the run clustered; null otherwise. */
  representation?: "classical" | "quantum" | null;
  state: JobState;
  stage: string | null;
  submitted_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  /** Live API only: set when a job ended before the package wrote a record (then GET /runs/{id} is 404). */
  error?: string | null;
}

export interface Comparison {
  comparison_id: string;
  runs: RunStatus[];
}

export interface MetricValue {
  value: number | null;
  reason: string | null;
}

export type Counters = Record<
  "objective_evaluations" | "circuit_executions" | "shots" | "gradient_evaluations",
  number | null
>;

// Typed views of the record fields the UI reads. Everything else stays open-ended.
export interface SolverOutput {
  sample_ids: string[];
  labels: number[] | null;
  status: string;
  valid: boolean;
  reason: string | null;
  objective_value: number | null;
}

export interface PartitionOutput {
  valid: boolean | null;
  reason: string | null;
  cluster_sizes: Record<string, number> | null;
  observed_clusters: number | null;
  singleton_count: number | null;
}

export interface SampledPartition {
  bitstring: string;
  count: number;
  cost: number;
  valid: boolean;
}

export interface QaoaOutput {
  circuit: { p: number; parameter_names?: string[]; resources: {
    qubits: number; rzz_per_layer: number; single_qubit_gates?: number; two_qubit_gates?: number;
  } };
  final_sampling?: {
    policy: string;
    shots: number;
    valid_shots: number;
    sampled_mean_cost: number;
    selected: SampledPartition | null;
    most_frequent: SampledPartition;
  };
  ideal_expected_cost?: number | null;
  /** #49: expectation of the configured (possibly noisy) distribution at the run's angles. */
  exact_probability_expectation?: { value: number; distribution: "ideal" | "noise_configured" } | null;
  parameters?: number[];
}

export interface RecordOutputs {
  solver: SolverOutput | null;
  partition?: PartitionOutput;
  optimizer: { termination_reason: string; resources: Counters } | null;
  qaoa?: QaoaOutput;
  evaluation?: { reference_labels: { sample_ids: string[]; diagnosis: string[] } | null };
  artifacts: { files: string[] };
  [key: string]: unknown;
}

export interface NoiseConfig {
  gate: { channel: string; placement: string; after_one_qubit: number; per_wire_after_two_qubit: number; source: string | null } | null;
  readout: { channel: string; placement: string; source: string | null;
    wires: { wire: number; p_meas0_prep1: number; p_meas1_prep0: number }[] } | null;
}

export interface RecordConfiguration {
  method?: string;
  execution?: { mode?: string; backend?: string; hardware?: boolean; qubits?: number; noise?: NoiseConfig | null;
    gate_basis?: string[]; decomposition?: string | null } | null;
  parameters?: { names: string[]; mode: "fixed" | "optimized"; fixed: number[] | null; initial: number[] | null;
    source_run_id?: string | null } | null;
  optimizer?: { method: string } | null;
  budget?: { max_objective_evaluations: number; max_shots: number } | null;
  [key: string]: unknown;
}

export interface RunRecord {
  schema_version: number;
  kind: string;
  run_id: string;
  sample_ids: string[];
  status: "completed" | "failed";
  failure_reason: string | null;
  validity: { valid: boolean | null; reason: string | null };
  configuration: RecordConfiguration;
  seeds: Record<string, number | null>;
  code: { commit: string | null; dirty: boolean | null };
  dataset: {
    id: string;
    sha256: string | null;
    selection?: { method: string; n_samples: number; seed: number; labels_used: boolean };
    [key: string]: unknown;
  };
  outputs: RecordOutputs;
  metrics: Record<string, MetricValue>;
  resources: {
    training: Counters;
    final: Counters;
    diagnostic: Counters;
    total: Counters;
    unavailable: Record<string, string>;
  };
  timing: {
    boundary: string;
    started_at_utc?: string;
    finished_at_utc?: string;
    end_to_end_seconds: number | null;
    metrics_seconds: number | null;
    components_seconds: Record<string, number>;
  };
}

export interface DisplayProjection {
  available: boolean;
  reason?: string;
  method?: string;
  label?: string;
  sample_ids?: string[];
  coordinates?: [number, number][];
}

export interface RunEnvelope {
  run_id: string;
  comparison_id: string | null;
  method: string;
  state: JobState;
  links: Record<string, string>;
  display_projection: DisplayProjection;
  record: RunRecord;
  /** Present when the run clustered quantum-assisted PCA coordinates (#71). */
  representation_fit?: RepresentationFit;
  /** #78: present on every run of a classical-versus-quantum PCA comparison. */
  representation_comparison?: RepresentationComparison;
}

/** One row of `summary_rows` (plus its per-metric and per-counter columns). */
export interface RunSummaryRow {
  run_id: string;
  kind: string;
  method: string;
  dataset: string;
  status: "completed" | "failed";
  valid: boolean | null;
  reason: string | null;
  end_to_end_seconds: number | null;
  shots: number | null;
  metric_silhouette: number | null;
  metric_silhouette_reason: string | null;
  metric_ari: number | null;
  metric_ari_reason: string | null;
  [column: string]: unknown;
}

export const EXPORT_FILES = ["record.json", "record.csv", "summary.csv", "input_features.csv"] as const;
/** The fit record of a quantum-assisted PCA run (#71); offered only when the run's links include it. */
export const FIT_EXPORT = "representation_fit.json" as const;
export type ExportFile = (typeof EXPORT_FILES)[number] | typeof FIT_EXPORT;

export interface ApiErrorBody {
  code: string;
  message: string;
  field?: string;
  limit?: number;
  value?: unknown;
  /** e.g. 410 results_removed: {reason: "received" | "expired", removed_at, …} (#77). */
  details?: Record<string, unknown>;
}

export class ApiError extends Error {
  readonly status: number;
  readonly body: ApiErrorBody;

  constructor(status: number, body: ApiErrorBody) {
    super(body.message);
    this.status = status;
    this.body = body;
  }
}

// ---- Saved notebook studies (#65): read-only, never executed by the API --------------------------
export type StudyKind = "full_feature_pca" | "zne" | "pca_clustering" | "two_feature_pca" | "optimizer_comparison";
export type StudyStatus = "completed" | "partial" | "failed" | "incomplete" | "malformed";

export interface StudySummary {
  study_id: string;
  kind: StudyKind;
  status: StudyStatus;
  reason: string | null;
  /** When the files were saved on the server (file time), not when the study ran. */
  saved_at: string | null;
  /** Relative to the results folder, never an absolute path. */
  location: string;
  code_commit: string | null;
  artifacts: number;
}

export interface StudyKindEntry {
  kind: StudyKind;
  title: string;
  description: string;
  notebook: string;
  folder: string;
  studies: StudySummary[];
}

export interface StudyArtifact {
  path: string;
  media_type: string;
  bytes: number | null;
  present: boolean;
}

export interface StudyDetail {
  study_id: string;
  kind: StudyKind;
  title: string;
  notebook: string;
  location: string;
  saved_at: string | null;
  status: StudyStatus;
  reason: string | null;
  code: Record<string, unknown>;
  versions: Record<string, string>;
  dataset_sha256: string | null;
  configuration: Record<string, unknown> | null;
  configuration_sha256: string | null;
  /** Kind-specific (see docs/application_contract.md, Saved studies); null when unreadable. */
  result: Record<string, any> | null;  // eslint-disable-line @typescript-eslint/no-explicit-any
  artifacts: StudyArtifact[];
}

/** The single adapter the UI talks to; #26 replaces the fixture implementation with HTTP. */
export interface ApiClient {
  readonly mode: "fixture" | "live";
  getCapabilities(): Promise<Capabilities>;
  listDatasets(): Promise<DatasetSummary[]>;
  validateDataset(datasetId: string): Promise<DatasetValidation>;
  submitRuns(request: SubmitRequest, idempotencyKey: string): Promise<SubmitResponse>;
  getComparison(comparisonId: string): Promise<Comparison>;
  getRunStatus(runId: string): Promise<RunStatus>;
  getRun(runId: string): Promise<RunEnvelope>;
  listRuns(): Promise<RunSummaryRow[]>;
  exportFile(runId: string, file: ExportFile): Promise<Blob>;
  listStudies(): Promise<StudyKindEntry[]>;
  getStudy(kind: StudyKind, studyId: string): Promise<StudyDetail>;
  getStudyArtifact(kind: StudyKind, studyId: string, path: string): Promise<Blob>;
  /** #77: the finished submission's result bundle, as text, with the server's digest. */
  getBundle(comparisonId: string, jobToken: string): Promise<DownloadedBundle>;
  /** #77: confirm the bundle with this digest was saved; idempotent. */
  acknowledgeReceipt(comparisonId: string, jobToken: string, bundleSha256: string): Promise<Receipt>;
  /** #83: queue a frozen-parameter ZNE diagnostic of a completed QAOA run. */
  submitZne(request: ZneRequest, idempotencyKey: string): Promise<SubmitResponse>;
  getDiagnostic(diagnosticId: string): Promise<Diagnostic>;
}
