import type { Capabilities, DatasetSummary, DatasetValidation } from "../api/types";
import { Section } from "../components/common";
import type { Loadable } from "../state/loadable";

interface Props {
  datasets: Loadable<DatasetSummary[]>;
  capabilities: Capabilities | null;
  selected: string;
  validation: Loadable<DatasetValidation>;
  onSelect: (datasetId: string) => void;
  onRetry: () => void;
  onContinue: () => void;
}

export function DatasetScreen({ datasets, capabilities, selected, validation, onSelect, onRetry, onContinue }: Props) {
  const upload = capabilities?.options.find((o) => o.id === "csv_upload");
  return (
    <>
      <Section title="Choose data" id="dataset-title">
        {datasets.status === "loading" && <p role="status">Loading datasets…</p>}
        {datasets.status === "error" && <p role="alert">Could not load datasets: {datasets.message}</p>}
        {datasets.status === "ready" && (
          <fieldset>
            <legend>Dataset</legend>
            {datasets.data.map((d) => (
              <label key={d.dataset_id} className="option">
                <input type="radio" name="dataset" value={d.dataset_id} checked={selected === d.dataset_id}
                  onChange={() => onSelect(d.dataset_id)} />
                <span>
                  {d.name} <span className="muted">({d.license}{d.demo ? `; ${d.demo}` : ""})</span>
                </span>
              </label>
            ))}
            <label className="option disabled">
              <input type="radio" name="dataset" disabled aria-describedby="upload-reason" />
              <span>
                Upload CSV <span className="pill">planned</span>{" "}
                <span className="muted" id="upload-reason">{upload?.reason ?? "Not available yet"}</span>
              </span>
            </label>
          </fieldset>
        )}
      </Section>

      <Section title="Validation" id="validation-title">
        <div aria-live="polite">
          {validation.status === "loading" && <p role="status">Validating…</p>}
          {validation.status === "error" && (
            <div role="alert">
              <p>Validation could not run: {validation.message}</p>
              <button type="button" onClick={onRetry}>Try again</button>
            </div>
          )}
          {validation.status === "ready" && <ValidationResult v={validation.data} />}
        </div>
        <div className="actions">
          <button type="button" className="primary" onClick={onContinue}
            disabled={validation.status !== "ready" || !validation.data.valid}>
            Continue to features
          </button>
        </div>
      </Section>
    </>
  );
}

const SHOWN_PROBLEMS = 10;

function ProblemItem({ p }: { p: DatasetValidation["problems"][number] }) {
  return (
    <li className="reason">
      {p.row !== null && <>Row {p.row}</>}{p.column && <>, column <code>{p.column}</code></>}: {p.message}{" "}
      <span className="muted">({p.code})</span>
    </li>
  );
}

function ValidationResult({ v }: { v: DatasetValidation }) {
  if (!v.valid) {
    const extra = v.problems.slice(SHOWN_PROBLEMS);
    return (
      <div className="validation-failed">
        <p><strong>✕ Validation failed.</strong> Fix the file and validate again; nothing can run on it.</p>
        <p>{v.problems.length === 1 ? "1 problem" : `${v.problems.length.toLocaleString("en-US")} problems`}:</p>
        <ul>
          {v.problems.slice(0, SHOWN_PROBLEMS).map((p, i) => <ProblemItem key={i} p={p} />)}
        </ul>
        {extra.length > 0 && (
          <details>
            <summary>Show the other {extra.length.toLocaleString("en-US")} problems</summary>
            <ul>{extra.map((p, i) => <ProblemItem key={i} p={p} />)}</ul>
          </details>
        )}
      </div>
    );
  }
  const c = v.checks!;
  return (
    <div className="validation-passed">
      <p><strong>✓ Validation passed.</strong></p>
      <dl className="facts">
        <dt>Rows</dt><dd>{v.n_rows}</dd>
        <dt>Numeric features</dt><dd>{v.features.length}</dd>
        <dt>Unique IDs</dt><dd>{c.unique_ids ? "yes" : "no"}</dd>
        <dt>Missing values</dt><dd>{c.missing_values} (policy: rejected, no imputation)</dd>
        <dt>Checksum</dt>
        <dd><code>{v.source.sha256?.slice(0, 8)}…</code> {v.source.checksum_matches_documented ? "matches data/README.md" : "does not match the documented checksum"}</dd>
        {v.reference && (
          <>
            <dt>Reference column</dt>
            <dd>
              “{v.reference.name}” ({Object.entries(v.reference.counts).map(([k, n]) => `${k} ${n}`).join(" / ")}):
              evaluation only, never a feature
            </dd>
          </>
        )}
      </dl>
    </div>
  );
}
