// The ids of the jobs created in this browser, newest first, kept in localStorage['studio.jobs'].
// Pure helpers (tested) plus thin read/write wrappers that take the Storage to use.

export const JOB_LIST_KEY = 'studio.jobs';
export const MAX_SAVED_JOBS = 50;

// Same shape as lib/ids.ts (that module imports node:crypto, so it stays server-side).
const JOB_ID = /^j[a-z2-7]{20}$/;

export function looksLikeJobId(value: unknown): value is string {
  return typeof value === 'string' && JOB_ID.test(value);
}

/** Well-formed ids only, first occurrence wins, at most MAX_SAVED_JOBS. */
function normalize(ids: readonly unknown[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const id of ids) {
    if (!looksLikeJobId(id) || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
    if (out.length === MAX_SAVED_JOBS) break;
  }
  return out;
}

/** The stored value as a clean id list; anything unreadable becomes []. */
export function parseJobList(raw: string | null | undefined): string[] {
  if (!raw) return [];
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    return [];
  }
  return Array.isArray(data) ? normalize(data) : [];
}

/** Put `id` at the front (moving it if already present), keeping at most MAX_SAVED_JOBS. */
export function addJobId(list: readonly string[], id: string): string[] {
  return looksLikeJobId(id) ? normalize([id, ...list]) : normalize(list);
}

export function removeJobId(list: readonly string[], id: string): string[] {
  return list.filter((x) => x !== id);
}

type KeyValue = Pick<Storage, 'getItem' | 'setItem'>;

export function readJobList(storage: KeyValue): string[] {
  try {
    return parseJobList(storage.getItem(JOB_LIST_KEY));
  } catch {
    return []; // storage disabled (private mode, blocked cookies)
  }
}

function writeJobList(storage: KeyValue, ids: string[]): void {
  try {
    storage.setItem(JOB_LIST_KEY, JSON.stringify(ids));
  } catch {
    // Quota or disabled storage: the list is a convenience, so fail quietly.
  }
}

export function rememberJobId(storage: KeyValue, id: string): string[] {
  const next = addJobId(readJobList(storage), id);
  writeJobList(storage, next);
  return next;
}

export function forgetJobId(storage: KeyValue, id: string): string[] {
  const next = removeJobId(readJobList(storage), id);
  writeJobList(storage, next);
  return next;
}
