import { FixtureApiClient } from "./fixtureClient";
import type { ApiClient } from "./types";

/** The app's only API entry point. #26 adds the live HTTP client and selects it here. */
export function createApiClient(): ApiClient {
  return new FixtureApiClient();
}
