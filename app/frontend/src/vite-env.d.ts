/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** "live" selects the HTTP client (also selected by `--mode live`). */
  readonly VITE_API_MODE?: string;
  /** API root for the live client; default "/api/v1" (served through the Vite proxy). */
  readonly VITE_API_BASE?: string;
}
