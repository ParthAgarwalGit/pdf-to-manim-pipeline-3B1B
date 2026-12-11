// Display formatters for money, sizes, durations and times. Pure; `now` is always passed in.

const MINUTE_MS = 60_000;
const HOUR_MS = 60 * MINUTE_MS;
const DAY_MS = 24 * HOUR_MS;

const pad2 = (n: number) => String(n).padStart(2, '0');

/** Money with cents: "$1.20", "<$0.01" for a sliver, "—" when unknown. */
export function formatUsd(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  const v = Math.max(0, value);
  if (v > 0 && v < 0.005) return '<$0.01';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** A budget or cap: whole dollars stay whole ("$4", "$30"), anything else gets cents. */
export function formatBudget(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—';
  return Number.isInteger(value) ? `$${Math.max(0, value)}` : formatUsd(value);
}

/** File sizes in binary units, matching the server's MB limit (1 MB = 1024 × 1024 bytes). */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Elapsed time: "45s", "4m 05s", "1h 02m". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return '—';
  const s = Math.floor(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${pad2(s % 60)}s`;
  return `${Math.floor(m / 60)}h ${pad2(m % 60)}m`;
}

/** A video length as a clock: "4:05", "1:02:03". */
export function formatClock(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return '—';
  const s = Math.round(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h > 0 ? `${h}:${pad2(m)}:${pad2(s % 60)}` : `${m}:${pad2(s % 60)}`;
}

/** "just now", "5m ago", "3h ago", "2d ago"; future times read "in 5m". */
export function formatRelative(when: string | number | null | undefined, now: number): string {
  if (when === null || when === undefined) return '—';
  const t = typeof when === 'string' ? Date.parse(when) : when;
  if (!Number.isFinite(t)) return '—';
  const diff = now - t;
  const abs = Math.abs(diff);
  const future = diff < 0;
  if (abs < 45_000) return future ? 'in a moment' : 'just now';
  let text: string;
  const minutes = Math.max(1, Math.round(abs / MINUTE_MS));
  const hours = Math.round(abs / HOUR_MS);
  if (minutes < 60) text = `${minutes}m`;
  else if (hours < 24) text = `${hours}h`;
  else text = `${Math.round(abs / DAY_MS)}d`;
  return future ? `in ${text}` : `${text} ago`;
}

/** "25 Dec 2026" in the viewer's time zone (or the one given). */
export function formatDate(iso: string | null | undefined, timeZone?: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone }).format(d);
}

/** "11 Dec 2026, 14:05" in the viewer's time zone (or the one given). */
export function formatDateTime(iso: string | null | undefined, timeZone?: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return new Intl.DateTimeFormat('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
    timeZone,
  }).format(d);
}

/** An IST calendar day 'YYYY-MM-DD' as "Fri 11 Dec" (the date itself, no zone shift). */
export function formatIstDay(day: string | null | undefined): string {
  if (!day || !/^\d{4}-\d{2}-\d{2}$/.test(day)) return '—';
  const d = new Date(`${day}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return '—';
  return new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' })
    .format(d)
    .replace(',', '');
}

/** A target length choice: "Auto" or "5 min". */
export function formatTargetMinutes(minutes: number | null): string {
  return minutes === null ? 'Auto' : `${minutes} min`;
}
