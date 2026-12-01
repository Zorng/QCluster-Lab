// Shapes from docs/application_contract.md (Issue #24). Run records are the unchanged
// v1 records from the Python runner, so only the fields the UI reads are typed here.

export type CapabilityStatus = "supported" | "planned" | "demonstration_only";

export interface Capability {
  area: string;
  id: string;
  status: CapabilityStatus;
  reason?: string;
  limits?: Record<string, { min?: number; max?: number }>;
  optimizers?: string[];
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

export interface MethodRequest {
  method: MethodId;
  config?: Record<string, unknown>;
  graph?: Record<string, unknown>;
  optimizer?: Record<string, unknown>;
  budget?: Record<string, unknown>;
  initial_parameters?: number[];
  parameters?: number[];
}

export interface SubmitRequest {
  dataset_id: string;
  subset: { n_samples: number; seed: number };
  features?: string[];
  preprocessing: { scaling: "zscore" | "range"; pca_components: number | null };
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
}

export interface RunStatus {
  run_id: string;
  comparison_id: string | null;
  method: string;
  state: JobState;
  stage: string | null;
  submitted_at: string | null;
  started_at: string | null;
  finished_at: string | null;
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
  circuit: { p: number; resources: { qubits: number; rzz_per_layer: number } };
  final_sampling?: {
    policy: string;
    shots: number;
    valid_shots: number;
    sampled_mean_cost: number;
    selected: SampledPartition | null;
    most_frequent: SampledPartition;
  };
  ideal_expected_cost?: number;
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

export interface RecordConfiguration {
  method?: string;
  execution?: { mode?: string; backend?: string; hardware?: boolean; qubits?: number } | null;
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
export type ExportFile = (typeof EXPORT_FILES)[number];

export interface ApiErrorBody {
  code: string;
  message: string;
  field?: string;
  limit?: number;
  value?: unknown;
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
}
