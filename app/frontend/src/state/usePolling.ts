import { useEffect, useRef } from "react";

/**
 * Call `poll` every `intervalMs` while `active`. Stops when `poll` resolves `true` (finished),
 * when `active` becomes false, or when the component unmounts. Calls never overlap.
 */
export function usePolling(poll: () => Promise<boolean>, intervalMs: number, active: boolean): void {
  const latest = useRef(poll);
  latest.current = poll;

  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      if (stopped) return;
      let done = false;
      try {
        done = await latest.current();
      } catch {
        done = false;
      }
      if (!stopped && !done) timer = setTimeout(tick, intervalMs);
    };
    // Start on a timer, not synchronously, so a StrictMode remount cancels the first call
    // before it runs (polls can have side effects, such as advancing a replay).
    timer = setTimeout(tick, 0);
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
  }, [active, intervalMs]);
}
