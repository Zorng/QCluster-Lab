import { FixtureApiClient, type Scenario } from "./fixtureClient";
import { HttpApiClient } from "./httpClient";
import type { ApiClient } from "./types";

export const SCENARIOS: { id: Scenario; label: string }[] = [
  { id: "demo", label: "Demo data" },
  { id: "worst", label: "Worst case" },
  { id: "empty", label: "Empty" },
  { id: "one", label: "One" },
  { id: "huge", label: "1,000 runs" },
];

/** Dev-only: `?data=worst` (etc.) picks a break-ui data set. Production builds always use the demo data. */
export function scenarioFromUrl(): Scenario {
  if (!import.meta.env.DEV) return "demo";
  const value = new URLSearchParams(window.location.search).get("data");
  return SCENARIOS.some((s) => s.id === value) ? (value as Scenario) : "demo";
}

/** Live when started with `--mode live` (npm run dev:live / build:live) or VITE_API_MODE=live. */
export function apiMode(env: { MODE?: string; VITE_API_MODE?: string } = import.meta.env): "fixture" | "live" {
  return env.VITE_API_MODE === "live" || env.MODE === "live" ? "live" : "fixture";
}

/** The app's only API entry point: the live HTTP client (#26) or the fixture replay (#25). */
export function createApiClient(): ApiClient {
  return apiMode() === "live"
    ? new HttpApiClient(import.meta.env.VITE_API_BASE ?? "/api/v1")
    : new FixtureApiClient({ scenario: scenarioFromUrl() });
}
