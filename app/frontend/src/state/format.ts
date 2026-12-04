// Display helpers. Null always means unavailable/unknown, never zero.
import { ApiError } from "../api/types";

export const METHOD_LABELS: Record<string, string> = {
  kmeans: "K-Means", spectral: "Spectral", qaoa: "QAOA", zne_diagnostic: "ZNE diagnostic", fixture: "Fixture runner",
};

export function formatNumber(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined) return "unknown";
  if (Number.isInteger(value)) return value.toLocaleString("en-US");
  return value.toFixed(digits);
}

export function formatSeconds(value: number | null | undefined): string {
  if (value === null || value === undefined) return "not measured";
  if (value < 0.01) return `${(value * 1000).toFixed(1)} ms`;
  if (value < 60) return `${value.toFixed(2)} s`;
  // Long runs roll up so "5432.10 s" reads as "1 h 30 min 32 s".
  const total = Math.round(value);
  const [h, m, s] = [Math.floor(total / 3600), Math.floor((total % 3600) / 60), total % 60];
  return [h && `${h} h`, (h || m) && `${m} min`, `${s} s`].filter(Boolean).join(" ");
}

export function shortId(id: string): string {
  return id.length > 16 ? `${id.slice(0, 12)}…` : id;
}

export function humanReason(reason: string | null | undefined): string {
  if (!reason) return "";
  return reason.replace(/_/g, " ");
}

/** One wording for every error the UI shows; API errors keep their status and code. */
export function describeError(error: unknown): string {
  if (error instanceof ApiError) {
    const field = error.body.field ? ` (${error.body.field})` : "";
    return `${error.body.message}${field} [${error.status} ${error.body.code}]`;
  }
  return error instanceof Error ? `${error.message}. Check your connection and try again.` : String(error);
}
