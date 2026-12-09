import { SCENARIOS, scenarioFromUrl } from "../api";

/** Dev-only: switch the fixture data set with `?data=` (demo, worst, empty, one, huge). */
export function DataToggle() {
  if (!import.meta.env.DEV) return null;
  const current = scenarioFromUrl();
  const choose = (id: string) => {
    const url = new URL(window.location.href);
    if (id === "demo") url.searchParams.delete("data"); else url.searchParams.set("data", id);
    window.location.assign(url.toString());
  };
  return (
    <div className="data-toggle" role="radiogroup" aria-label="Development data set">
      {SCENARIOS.map((s) => (
        <button key={s.id} type="button" role="radio" aria-checked={current === s.id}
          className={current === s.id ? "on" : ""} onClick={() => choose(s.id)}>
          {s.label}
        </button>
      ))}
    </div>
  );
}
