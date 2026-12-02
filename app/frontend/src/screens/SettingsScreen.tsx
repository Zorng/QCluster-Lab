import { useState } from "react";
import { NumberField, Section, inputClass } from "../components/common";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { DEFAULT_SETTINGS, runDefaultErrors, type DisplaySettings, type RunDefaults, type Settings } from "../state/settings";

interface Props {
  settings: Settings;
  onChange: (next: Settings) => void;
}

const radioRow = "flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-sm transition-colors has-[:checked]:border-primary has-[:checked]:bg-secondary/60 hover:bg-muted/60";

function Choice<T extends string | number>({ legend, name, value, options, onChange }: {
  legend: string; name: string; value: T; options: [T, string][]; onChange: (v: T) => void;
}) {
  return (
    <fieldset className="space-y-2">
      <legend className="mb-1 text-sm font-medium">{legend}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map(([v, label]) => (
          <label key={String(v)} className={radioRow}>
            <input type="radio" name={name} className="size-4 accent-primary" checked={value === v} onChange={() => onChange(v)} />
            {label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function SettingsScreen({ settings, onChange }: Props) {
  // Run defaults are edited as a draft and saved together, so a half-typed value never becomes a default.
  const [draft, setDraft] = useState<RunDefaults>(settings.runDefaults);
  const [saved, setSaved] = useState<string | null>(null);
  const errors = runDefaultErrors(draft);
  const valid = Object.keys(errors).length === 0;
  const dirty = JSON.stringify(draft) !== JSON.stringify(settings.runDefaults);
  const set = <K extends keyof RunDefaults>(key: K) => (value: RunDefaults[K]) => { setSaved(null); setDraft({ ...draft, [key]: value }); };
  const setDisplay = <K extends keyof DisplaySettings>(key: K) => (value: DisplaySettings[K]) =>
    onChange({ ...settings, display: { ...settings.display, [key]: value } });

  return (
    <>
      <Section title="Settings" id="settings-title" description="Stored in this browser only. Nothing here is sent to the server.">
        <div className="grid gap-6 lg:grid-cols-3">
          <Choice legend="Theme" name="theme" value={settings.display.theme} onChange={setDisplay("theme")}
            options={[["system", "Match system"], ["light", "Light"], ["dark", "Dark"]]} />
          <Choice legend="Decimals for scores and angles" name="decimals" value={settings.display.decimals} onChange={setDisplay("decimals")}
            options={[[2, "0.12"], [3, "0.123"], [4, "0.1234"]]} />
          <Choice legend="Motion" name="motion" value={settings.display.motion} onChange={setDisplay("motion")}
            options={[["system", "Match system"], ["reduce", "Reduce"]]} />
        </div>
      </Section>

      <Section title="Run defaults" id="defaults-title"
        description="What a new Experiment form starts from. Presets still set their own subset size, seed and methods; the experiment already open keeps its values.">
        <form className="space-y-6" onSubmit={(e) => {
          e.preventDefault();
          if (!valid) return;
          onChange({ ...settings, runDefaults: draft });
          setSaved("Saved. New experiments start from these values.");
        }}>
          <fieldset className="space-y-3">
            <legend className="mb-1 text-sm font-medium">Preprocessing</legend>
            <div className="flex flex-wrap gap-3">
              <label className="flex min-w-36 flex-1 flex-col gap-1.5 text-sm font-medium">Scaling
                <select className={inputClass} value={draft.scaling} onChange={(e) => set("scaling")(e.target.value as RunDefaults["scaling"])}>
                  <option value="zscore">z-score</option><option value="range">range</option>
                </select>
              </label>
              <NumberField label="PCA components" value={draft.pcaComponents} min={1} error={errors.pcaComponents} onChange={set("pcaComponents")} />
            </div>
          </fieldset>
          <fieldset className="space-y-3">
            <legend className="mb-1 text-sm font-medium">K-Means</legend>
            <div className="flex flex-wrap gap-3">
              <NumberField label="Default starts" value={draft.kmeansNInit} min={1} error={errors.kmeansNInit} onChange={set("kmeansNInit")} />
              <NumberField label="Default K-Means seed" value={draft.kmeansSeed} min={0} error={errors.kmeansSeed} onChange={set("kmeansSeed")} />
            </div>
          </fieldset>
          <fieldset className="space-y-3">
            <legend className="mb-1 text-sm font-medium">QAOA</legend>
            <div className="flex flex-wrap gap-3">
              <NumberField label="Default depth p" value={draft.qaoaP} min={1} error={errors.qaoaP} onChange={set("qaoaP")} />
              <NumberField label="Default penalty λ" step={0.1} value={draft.penalty} min={0} error={errors.penalty} onChange={set("penalty")} />
              <NumberField label="Default QAOA seed" value={draft.qaoaSeed} min={0} error={errors.qaoaSeed} onChange={set("qaoaSeed")} />
              <NumberField label="Default final shots" value={draft.finalShots} min={1} error={errors.finalShots} onChange={set("finalShots")} />
            </div>
            <div className="flex flex-wrap gap-3">
              <label className="flex min-w-36 flex-1 flex-col gap-1.5 text-sm font-medium">Default optimizer
                <select className={inputClass} value={draft.optimizer} onChange={(e) => set("optimizer")(e.target.value as RunDefaults["optimizer"])}>
                  <option value="cobyla">COBYLA</option><option value="spsa">SPSA</option><option value="adam">ADAM</option>
                </select>
              </label>
              <NumberField label="Default training shots (0 = exact)" value={draft.optimizationShots} min={0} error={errors.optimizationShots} onChange={set("optimizationShots")} />
              <NumberField label="Default budget (evaluations)" value={draft.maxEvaluations} min={1} error={errors.maxEvaluations} onChange={set("maxEvaluations")} />
              <NumberField label="Default starting angle" step={0.1} value={draft.initialAngle} error={errors.initialAngle} onChange={set("initialAngle")} />
            </div>
          </fieldset>
          <div className="flex flex-wrap items-center justify-end gap-3">
            {saved && <span role="status" className="mr-auto text-sm text-success">{saved}</span>}
            <Button type="button" variant="outline" className="press" onClick={() => { setSaved(null); setDraft(DEFAULT_SETTINGS.runDefaults); }}>
              Restore built-in defaults
            </Button>
            <Button type="submit" className={cn("press")} disabled={!valid || !dirty}>Save defaults</Button>
          </div>
        </form>
      </Section>
    </>
  );
}
