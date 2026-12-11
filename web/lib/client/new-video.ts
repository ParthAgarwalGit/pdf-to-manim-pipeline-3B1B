// The new-video form's pure helpers: defaults, per-mode budgets, the length choices and the
// copy for each step that can fail (create → upload → submit).

import { TARGET_MINUTES } from '@/lib/options';
import type { JobOptions, Mode } from '@/lib/types';
import { ApiError, errorMessage, type StudioStatus, UploadError } from './api';

export const DEFAULT_OPTIONS: JobOptions = {
  mode: 'brief',
  voice: 'female',
  presenter: false,
  objectShots: false,
  audience: 'undergraduate',
  targetMinutes: null,
};

/** The server's defaults, used until GET /api/status answers. */
export const FALLBACK_LIMITS: StudioStatus['limits'] = {
  maxPdfMb: 40,
  briefBudgetUsd: 4,
  deepBudgetUsd: 30,
  retentionDays: 14,
};

export function modeBudget(limits: StudioStatus['limits'], mode: Mode): number {
  return mode === 'deep' ? limits.deepBudgetUsd : limits.briefBudgetUsd;
}

/** Each mode has its own length allowlist, so changing the mode resets the length to Auto. */
export function withMode(options: JobOptions, mode: Mode): JobOptions {
  return options.mode === mode ? options : { ...options, mode, targetMinutes: null };
}

/** The length select works in strings: "auto" or the minutes. Anything off the allowlist is Auto. */
export function lengthToValue(minutes: number | null): string {
  return minutes === null ? 'auto' : String(minutes);
}

export function valueToLength(mode: Mode, value: string): number | null {
  if (value === 'auto') return null;
  const n = Number(value);
  return TARGET_MINUTES[mode].includes(n) ? n : null;
}

/** The server's presigned PUT lives 1 h; stop reusing it a little before that. */
export const UPLOAD_URL_REUSE_MS = 50 * 60_000;

export function uploadUrlUsable(issuedAt: number, now: number): boolean {
  return now - issuedAt < UPLOAD_URL_REUSE_MS;
}

/** Copy for a failed POST /api/jobs. */
export function createErrorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.status === 429) return 'The queue is full right now. Try again later.';
    if (err.status === 503) return "The studio isn't set up yet.";
  }
  return errorMessage(err);
}

/** Copy for a failed PUT of the PDF; every one of these can be retried. */
export function uploadErrorMessage(err: unknown): string {
  if (err instanceof UploadError) {
    if (err.status === 403) return 'The upload link expired before the PDF arrived.';
    return err.message;
  }
  return errorMessage(err);
}
