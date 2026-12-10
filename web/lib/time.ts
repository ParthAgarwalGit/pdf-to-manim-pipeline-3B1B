const IST_OFFSET_MS = (5 * 60 + 30) * 60 * 1000; // Asia/Kolkata is UTC+05:30 all year (no DST)

/** The calendar day in Asia/Kolkata as 'YYYY-MM-DD'. */
export function istDay(ms: number = Date.now()): string {
  return new Date(ms + IST_OFFSET_MS).toISOString().slice(0, 10);
}

export function iso(ms: number): string {
  return new Date(ms).toISOString();
}

export const HOUR_MS = 60 * 60 * 1000;
export const DAY_MS = 24 * HOUR_MS;
