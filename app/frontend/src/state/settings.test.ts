import { DEFAULT_SETTINGS, loadSettings, runDefaultErrors, saveSettings } from "./settings";
import { defaultForm } from "./form";

const store = (value: string | null) => ({ getItem: () => value });

describe("settings", () => {
  it("falls back to defaults for missing, corrupted or out-of-range values", () => {
    expect(loadSettings(store(null))).toEqual(DEFAULT_SETTINGS);
    expect(loadSettings(store("{not json"))).toEqual(DEFAULT_SETTINGS);
    const loaded = loadSettings(store(JSON.stringify({
      runDefaults: { qaoaP: 99, penalty: 2.5, optimizer: "sgd", kmeansSeed: -1 },
      display: { theme: "dark", decimals: 7 },
    })));
    expect(loaded.runDefaults).toEqual({ ...DEFAULT_SETTINGS.runDefaults, penalty: 2.5 });
    expect(loaded.display).toEqual({ ...DEFAULT_SETTINGS.display, theme: "dark" });
  });

  it("round-trips through storage", () => {
    let saved = "";
    const next = { ...DEFAULT_SETTINGS, display: { ...DEFAULT_SETTINGS.display, decimals: 2 as const } };
    saveSettings(next, { setItem: (_k, v) => { saved = v; } });
    expect(loadSettings(store(saved))).toEqual(next);
  });

  it("reports invalid drafts by field", () => {
    expect(runDefaultErrors(DEFAULT_SETTINGS.runDefaults)).toEqual({});
    expect(runDefaultErrors({ ...DEFAULT_SETTINGS.runDefaults, qaoaP: 0, finalShots: Number.NaN })).toEqual({
      qaoaP: "Whole number from 1 to 10.", finalShots: "Not a valid value." });
  });

  it("is what a new experiment form starts from", () => {
    const form = defaultForm(["a", "b"], "wdbc", { ...DEFAULT_SETTINGS.runDefaults, qaoaP: 2, penalty: 3, initialAngle: 0.5, kmeansNInit: 4 });
    expect(form.qaoa).toMatchObject({ p: 2, penalty: 3, initialAngle: 0.5, frozenAngles: [0.5, 0.5, 0.5, 0.5] });
    expect(form.kmeans.nInit).toBe(4);
  });
});
