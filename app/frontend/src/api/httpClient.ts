// Live adapter (Issue #26): the same ApiClient interface as the fixture client, over HTTP to the
// FastAPI backend (Issue #39, app/backend). Screens cannot tell the two apart except by `mode`.
//
// Errors keep two kinds apart on purpose:
//  - the server answered with an error  -> ApiError (status + the contract's {code, message, field…});
//  - the server could not be reached     -> a plain Error, so a retry reuses the same Idempotency-Key
//    (the request may or may not have arrived; the key makes resending safe).
import {
  ApiError, type ApiClient, type ApiErrorBody, type Capabilities, type Comparison, type DatasetSummary,
  type DatasetValidation, type ExportFile, type RunEnvelope, type RunStatus, type RunSummaryRow, type SubmitRequest,
  type StudyDetail, type StudyKind, type StudyKindEntry, type SubmitResponse, type DownloadedBundle, type Receipt, type Diagnostic, type ZneRequest,
} from "./types";

export const BACKEND_START = ".venv/bin/uvicorn qcluster_api.app:create_app --factory --app-dir app/backend --port 8000";
const PAGE = 500;            // GET /runs page size: the backend's maximum

type Fetch = (input: string, init?: RequestInit) => Promise<Response>;

export class HttpApiClient implements ApiClient {
  readonly mode = "live" as const;
  private readonly base: string;
  private readonly fetchImpl: Fetch;

  /** `base` is the API root, e.g. "/api/v1" behind the Vite proxy, or a full URL. */
  constructor(base = "/api/v1", fetchImpl: Fetch = (input, init) => fetch(input, init)) {
    this.base = base.replace(/\/+$/, "");
    this.fetchImpl = fetchImpl;
  }

  private async send(path: string, init?: RequestInit): Promise<Response> {
    let response: Response;
    try {
      response = await this.fetchImpl(`${this.base}${path}`, init);
    } catch (error) {
      throw new Error(`Cannot reach the API at ${this.base} (${error instanceof Error ? error.message : String(error)})`);
    }
    if (!response.ok) throw await this.toApiError(response);
    return response;
  }

  private async json<T>(path: string, init?: RequestInit): Promise<T> {
    return (await this.send(path, init)).json() as Promise<T>;
  }

  /** The contract's error body when there is one; otherwise say what answered and how to fix it. */
  private async toApiError(response: Response): Promise<ApiError> {
    const text = await response.text().catch(() => "");
    try {
      const body = JSON.parse(text) as { error?: ApiErrorBody };
      if (body.error?.code && body.error.message) return new ApiError(response.status, body.error);
    } catch { /* not JSON: a proxy or server page, handled below */ }
    const gateway = [500, 502, 503, 504].includes(response.status);
    return new ApiError(response.status, {
      code: gateway ? "backend_unavailable" : `http_${response.status}`,
      message: gateway
        ? `The backend is not answering (${response.status}). Start it from the repository root: ${BACKEND_START}`
        : `The API answered ${response.status} ${response.statusText || ""}`.trim(),
    });
  }

  getCapabilities() {
    return this.json<Capabilities>("/capabilities");
  }

  async listDatasets() {
    return (await this.json<{ datasets: DatasetSummary[] }>("/datasets")).datasets;
  }

  validateDataset(datasetId: string) {
    return this.json<DatasetValidation>("/datasets/validate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataset_id: datasetId }),
    });
  }

  submitRuns(request: SubmitRequest, idempotencyKey: string) {
    return this.json<SubmitResponse>("/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey },
      body: JSON.stringify(request),
    });
  }

  getComparison(comparisonId: string) {
    return this.json<Comparison>(`/comparisons/${encodeURIComponent(comparisonId)}`);
  }

  getRunStatus(runId: string) {
    return this.json<RunStatus>(`/runs/${encodeURIComponent(runId)}/status`);
  }

  getRun(runId: string) {
    return this.json<RunEnvelope>(`/runs/${encodeURIComponent(runId)}`);
  }

  /** Every saved run, newest first, following the backend's X-Next-Cursor pages. */
  async listRuns() {
    const rows: RunSummaryRow[] = [];
    let cursor: string | null = null;
    do {
      const query: string = `?limit=${PAGE}${cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""}`;
      const response = await this.send(`/runs${query}`);
      rows.push(...((await response.json()) as RunSummaryRow[]));
      cursor = response.headers.get("X-Next-Cursor");
    } while (cursor);
    return rows;
  }

  async listStudies() {
    return (await this.json<{ kinds: StudyKindEntry[] }>("/studies")).kinds;
  }

  getStudy(kind: StudyKind, studyId: string) {
    return this.json<StudyDetail>(`/studies/${encodeURIComponent(kind)}/${encodeURIComponent(studyId)}`);
  }

  /** `path` is a manifest-relative path (it may contain "/"): each segment is encoded, the slashes kept. */
  async getStudyArtifact(kind: StudyKind, studyId: string, path: string) {
    const encoded = path.split("/").map(encodeURIComponent).join("/");
    return (await this.send(`/studies/${encodeURIComponent(kind)}/${encodeURIComponent(studyId)}/artifacts/${encoded}`)).blob();
  }

  async exportFile(runId: string, file: ExportFile) {
    return (await this.send(`/runs/${encodeURIComponent(runId)}/exports/${encodeURIComponent(file)}`)).blob();
  }

  /** The body as text, so its exact bytes can be checked against X-Bundle-SHA256 before parsing. */
  async getBundle(comparisonId: string, jobToken: string): Promise<DownloadedBundle> {
    const response = await this.send(`/comparisons/${encodeURIComponent(comparisonId)}/bundle`, { headers: { "X-Job-Token": jobToken } });
    let text: string;
    try {
      text = await response.text();
    } catch (error) {
      throw new Error(`The bundle download was interrupted (${error instanceof Error ? error.message : String(error)})`);
    }
    return { text, sha256: response.headers.get("X-Bundle-SHA256") };
  }

  submitZne(request: ZneRequest, idempotencyKey: string) {
    return this.json<SubmitResponse>("/diagnostics/zne", {
      method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": idempotencyKey }, body: JSON.stringify(request),
    });
  }

  getDiagnostic(diagnosticId: string) {
    return this.json<Diagnostic>(`/diagnostics/${encodeURIComponent(diagnosticId)}`);
  }

  acknowledgeReceipt(comparisonId: string, jobToken: string, bundleSha256: string) {
    return this.json<Receipt>(`/comparisons/${encodeURIComponent(comparisonId)}/receipt`, {
      method: "POST", headers: { "Content-Type": "application/json", "X-Job-Token": jobToken },
      body: JSON.stringify({ bundle_sha256: bundleSha256 }),
    });
  }
}
