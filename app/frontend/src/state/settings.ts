// User settings, kept in this browser only (localStorage). Nothing here is sent to the API:
// run defaults only change what a new Experiment form starts from.
import { createContext, useContext } from "react";

export type Optimizer = "cobyla" | "spsa" | "adam";

export interface RunDefaults {
  scaling: "zscore" | "range";
  pcaComponents: number;
  kmeansNInit: number;
  kmeansSeed: number;
  qaoaP: number;
  penalty: number;
  optimizationShots: number;
  finalShots: number;
  qaoaSeed: number;
  optimizer: Optimizer;
  maxEvaluations: number;
  initialAngle: number;
}

export interface DisplaySettings {
  theme: "system" | "light" | "dark";
  /** Decimals for scores (Silhouette, ARI) and other non-integer numbers. */
  decimals: 2 | 3 | 4;
  motion: "system" | "reduce";
}

export interface Settings {
  runDefaults: RunDefaults;
  display: DisplaySettings;
}

export const DEFAULT_SETTINGS: Settings = {
  runDefaults: {
    scaling: "zscore", pcaComponents: 2,
    kmeansNInit: 10, kmeansSeed: 42,
    qaoaP: 1, penalty: 1, optimizationShots: 0, finalShots: 1024, qaoaSeed: 1234,
    optimizer: "cobyla", maxEvaluations: 80, initialAngle: 0.2,
  },
  display: { theme: "system", decimals: 3, motion: "system" },
};

const KEY = "qcluster.settings.v1";

/** Rules a stored value must meet; anything else falls back to the default (never trusted blindly). */
const RUN_RULES: { [K in keyof RunDefaults]: (v: unknown) => boolean } = {
  scaling: (v) => v === "zscore" || v === "range",
  pcaComponents: (v) => Number.isInteger(v) && (v as number) >= 1,
  kmeansNInit: (v) => Number.isInteger(v) && (v as number) >= 1,
  kmeansSeed: (v) => Number.isInteger(v) && (v as number) >= 0 && (v as number) <= 2 ** 32 - 1,
  qaoaP: (v) => Number.isInteger(v) && (v as number) >= 1 && (v as number) <= 10,
  penalty: (v) => typeof v === "number" && Number.isFinite(v) && v >= 0,
  optimizationShots: (v) => Number.isInteger(v) && (v as number) >= 0,
  finalShots: (v) => Number.isInteger(v) && (v as number) >= 1,
  qaoaSeed: (v) => Number.isInteger(v) && (v as number) >= 0 && (v as number) <= 2 ** 32 - 1,
  optimizer: (v) => v === "cobyla" || v === "spsa" || v === "adam",
  maxEvaluations: (v) => Number.isInteger(v) && (v as number) >= 1,
  initialAngle: (v) => typeof v === "number" && Number.isFinite(v),
};
const DISPLAY_RULES: { [K in keyof DisplaySettings]: (v: unknown) => boolean } = {
  theme: (v) => v === "system" || v === "light" || v === "dark",
  decimals: (v) => v === 2 || v === 3 || v === 4,
  motion: (v) => v === "system" || v === "reduce",
};

function pick<T extends object>(defaults: T, rules: { [K in keyof T]: (v: unknown) => boolean }, stored: unknown): T {
  const source = (stored && typeof stored === "object" ? stored : {}) as Record<string, unknown>;
  const out = { ...defaults };
  (Object.keys(rules) as (keyof T)[]).forEach((k) => {
    if (rules[k](source[k as string])) out[k] = source[k as string] as T[keyof T];
  });
  return out;
}

/** Problems with a run-defaults draft, by field, for the Settings form. Empty when valid. */
export function runDefaultErrors(draft: RunDefaults): Partial<Record<keyof RunDefaults, string>> {
  const errors: Partial<Record<keyof RunDefaults, string>> = {};
  (Object.keys(RUN_RULES) as (keyof RunDefaults)[]).forEach((k) => {
    if (!RUN_RULES[k](draft[k])) errors[k] = k === "qaoaP" ? "Whole number from 1 to 10." : "Not a valid value.";
  });
  return errors;
}

export function loadSettings(storage: Pick<Storage, "getItem"> | undefined = globalThis.localStorage): Settings {
  try {
    const raw = JSON.parse(storage?.getItem(KEY) ?? "null") as Partial<Settings> | null;
    return {
      runDefaults: pick(DEFAULT_SETTINGS.runDefaults, RUN_RULES, raw?.runDefaults),
      display: pick(DEFAULT_SETTINGS.display, DISPLAY_RULES, raw?.display),
    };
  } catch {
    return DEFAULT_SETTINGS;   // corrupted or unavailable storage: use defaults, never crash
  }
}

export function saveSettings(settings: Settings, storage: Pick<Storage, "setItem"> | undefined = globalThis.localStorage): void {
  try { storage?.setItem(KEY, JSON.stringify(settings)); } catch { /* private mode or quota: keep in memory only */ }
}

export const SettingsContext = createContext<Settings>(DEFAULT_SETTINGS);
export const useSettings = () => useContext(SettingsContext);
