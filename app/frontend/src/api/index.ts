import { FixtureApiClient, type Scenario } from "./fixtureClient";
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

/** The app's only API entry point. #26 adds the live HTTP client and selects it here. */
export function createApiClient(): ApiClient {
  return new FixtureApiClient({ scenario: scenarioFromUrl() });
}
