// Small React hooks for the studio pages: visibility-aware polling, a ticking clock, and the
// saved job list in localStorage as an external store.

import { useEffect, useEffectEvent, useMemo, useState, useSyncExternalStore } from 'react';
import { forgetJobId, JOB_LIST_KEY, parseJobList, rememberJobId } from './job-list';

/**
 * Call `fn` every `intervalMs` while `enabled` and the tab is visible. Hidden tabs pause; on
 * becoming visible again it runs at once. Calls never overlap.
 */
export function usePolling(
  fn: () => unknown,
  intervalMs: number,
  enabled: boolean,
  { immediate = false }: { immediate?: boolean } = {},
): void {
  const run = useEffectEvent(fn);
  useEffect(() => {
    if (!enabled) return;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let inFlight = false;
    let disposed = false;
    const visible = () => document.visibilityState === 'visible';

    const tick = async () => {
      timer = null;
      if (!visible()) return; // resumed by the visibilitychange listener
      inFlight = true;
      try {
        await run();
      } catch {
        // callers report their own errors; keep polling
      } finally {
        inFlight = false;
      }
      if (!disposed && timer === null && visible()) timer = setTimeout(tick, intervalMs);
    };
    const onVisibility = () => {
      if (!visible()) {
        if (timer !== null) clearTimeout(timer);
        timer = null;
      } else if (timer === null && !inFlight) {
        void tick();
      }
    };

    timer = setTimeout(tick, immediate ? 0 : intervalMs);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      disposed = true;
      if (timer !== null) clearTimeout(timer);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [enabled, intervalMs, immediate]);
}

/** Date.now(), refreshed every `intervalMs`; null on the server and the first client render. */
export function useNow(intervalMs = 1000): number | null {
  const [now, setNow] = useState<number | null>(null);
  useEffect(() => {
    const tick = () => setNow(Date.now());
    const first = setTimeout(tick, 0);
    const id = setInterval(tick, intervalMs);
    return () => {
      clearTimeout(first);
      clearInterval(id);
    };
  }, [intervalMs]);
  return now;
}

const noSubscription = () => () => {};

/**
 * False on the server and during hydration, true afterwards. For output that depends on the
 * viewer (their time zone, the clock), so the server HTML never mismatches the first client render.
 */
export function useHydrated(): boolean {
  return useSyncExternalStore(
    noSubscription,
    () => true,
    () => false,
  );
}

// ---------------------------------------------------------------- saved jobs

const listeners = new Set<() => void>();

function subscribeJobList(onChange: () => void): () => void {
  listeners.add(onChange);
  const onStorage = (e: StorageEvent) => {
    if (e.key === null || e.key === JOB_LIST_KEY) onChange(); // another tab changed it
  };
  window.addEventListener('storage', onStorage);
  return () => {
    listeners.delete(onChange);
    window.removeEventListener('storage', onStorage);
  };
}

function jobListSnapshot(): string {
  try {
    return window.localStorage.getItem(JOB_LIST_KEY) ?? '';
  } catch {
    return '';
  }
}

const serverSnapshot = (): string | null => null;

/** The saved job ids, newest first; null until rendered in the browser. */
export function useSavedJobIds(): string[] | null {
  const raw = useSyncExternalStore<string | null>(subscribeJobList, jobListSnapshot, serverSnapshot);
  return useMemo(() => (raw === null ? null : parseJobList(raw)), [raw]);
}

function emit(): void {
  for (const l of listeners) l();
}

export function saveJobId(id: string): void {
  try {
    rememberJobId(window.localStorage, id);
  } catch {
    // storage unavailable
  }
  emit();
}

export function unsaveJobId(id: string): void {
  try {
    forgetJobId(window.localStorage, id);
  } catch {
    // storage unavailable
  }
  emit();
}
