// Job option allowlists, server-side budgets and env limits. Env is read at call time.

import { HttpError, isObject } from './http';
import type { Audience, JobOptions, Mode, Voice } from './types';

export const MODES: readonly Mode[] = ['brief', 'deep'];
export const VOICES: readonly Voice[] = ['female', 'male'];
export const AUDIENCES: readonly Audience[] = ['high-school', 'undergraduate', 'graduate'];
export const TARGET_MINUTES: Record<Mode, readonly (number | null)[]> = {
  brief: [null, 3, 5, 8],
  deep: [null, 15, 20, 30],
};

const OPTION_KEYS = ['mode', 'voice', 'presenter', 'objectShots', 'audience', 'targetMinutes'] as const;

/** Positive number from env, else the default (a bad value falls back rather than crashing). */
function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw.trim() === '') return fallback;
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

export interface Limits {
  maxPdfMb: number;
  maxQueued: number;
  retentionDays: number;
  dailyCapUsd: number;
  briefBudgetUsd: number;
  deepBudgetUsd: number;
}

export function limits(): Limits {
  return {
    maxPdfMb: envNumber('MAX_PDF_MB', 40),
    maxQueued: Math.floor(envNumber('MAX_QUEUED', 8)),
    retentionDays: envNumber('VIDEO_RETENTION_DAYS', 14),
    dailyCapUsd: envNumber('DAILY_CAP_USD', 60),
    briefBudgetUsd: envNumber('BRIEF_BUDGET_USD', 4),
    deepBudgetUsd: envNumber('DEEP_BUDGET_USD', 30),
  };
}

export function maxPdfBytes(): number {
  return Math.floor(limits().maxPdfMb * 1024 * 1024);
}

export function budgetFor(mode: Mode): number {
  const l = limits();
  return mode === 'deep' ? l.deepBudgetUsd : l.briefBudgetUsd;
}

/** Validate user-supplied options against the allowlists. Anything else → 400. */
export function parseOptions(input: unknown): JobOptions {
  const bad = (msg: string) => new HttpError(400, msg);
  if (!isObject(input)) throw bad('Options are missing.');
  for (const key of Object.keys(input)) {
    if (!(OPTION_KEYS as readonly string[]).includes(key)) throw bad(`Unknown option "${key.slice(0, 40)}".`);
  }
  const { mode, voice, presenter, objectShots, audience, targetMinutes } = input;
  if (!MODES.includes(mode as Mode)) throw bad('Mode must be brief or deep.');
  if (!VOICES.includes(voice as Voice)) throw bad('Voice must be female or male.');
  if (typeof presenter !== 'boolean') throw bad('Presenter must be true or false.');
  if (typeof objectShots !== 'boolean') throw bad('Object shots must be true or false.');
  if (!AUDIENCES.includes(audience as Audience)) throw bad('Audience must be high-school, undergraduate or graduate.');
  const allowed = TARGET_MINUTES[mode as Mode];
  if (targetMinutes === undefined || !allowed.includes(targetMinutes as number | null)) {
    throw bad(`Target length for a ${mode} video must be one of: ${allowed.map((m) => m ?? 'auto').join(', ')}.`);
  }
  return {
    mode: mode as Mode,
    voice: voice as Voice,
    presenter,
    objectShots,
    audience: audience as Audience,
    targetMinutes: targetMinutes as number | null,
  };
}

/** Display title from a file name: basename, minus .pdf, control chars stripped, trimmed, ≤ 120 chars. */
export function titleFromFileName(fileName: string): string {
  const base = fileName.split(/[\\/]/).pop() ?? '';
  const title = base
    .replace(/\.pdf$/i, '')
    .replace(/[\u0000-\u001f\u007f]/g, ' ')
    .trim()
    .slice(0, 120)
    .trim();
  return title || 'Untitled';
}
