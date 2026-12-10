// Body field validators. Each throws a 400 HttpError with a user-readable sentence.

import { HttpError, isObject } from './http';
import { isJobId } from './ids';
import type { Phase, WorkerReport } from './types';

export const PHASES: readonly Phase[] = [
  'queued',
  'starting',
  'reading',
  'planning',
  'writing',
  'voicing',
  'animating',
  'rendering',
  'presenter',
  'finishing',
  'uploading',
  'done',
];

const WORKER_STATES: readonly WorkerReport['state'][] = ['idle', 'busy', 'paused-cap'];

export function bad(message: string): HttpError {
  return new HttpError(400, message);
}

/** Collapse control characters and whitespace runs, trim, cap the length. */
export function cleanText(s: string, max: number): string {
  return s
    .replace(/[\u0000-\u001f\u007f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, max)
    .trim();
}

export function requireString(v: unknown, name: string, max: number): string {
  if (typeof v !== 'string' || v.trim() === '') throw bad(`${name} must be a non-empty string.`);
  if (v.length > max) throw bad(`${name} is too long.`);
  return v;
}

/** Optional free text: undefined → undefined, null → null, else cleaned (≤ max). */
export function optionalText(v: unknown, name: string, max: number): string | null | undefined {
  if (v === undefined || v === null) return v;
  if (typeof v !== 'string') throw bad(`${name} must be a string.`);
  return cleanText(v, max) || null;
}

export function requireInt(v: unknown, name: string, min: number, max = Number.MAX_SAFE_INTEGER): number {
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max) {
    throw bad(`${name} must be a whole number from ${min} to ${max}.`);
  }
  return v;
}

export function optionalInt(v: unknown, name: string): number | null | undefined {
  if (v === undefined || v === null) return v;
  return requireInt(v, name, 0, 1_000_000);
}

export function requireNumber(v: unknown, name: string, min: number, max = 1e9): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) {
    throw bad(`${name} must be a number from ${min} to ${max}.`);
  }
  return v;
}

export function optionalMoney(v: unknown, name: string): number | null | undefined {
  if (v === undefined || v === null) return v;
  return requireNumber(v, name, 0, 100_000);
}

export function requireBoolean(v: unknown, name: string): boolean {
  if (typeof v !== 'boolean') throw bad(`${name} must be true or false.`);
  return v;
}

export function requirePhase(v: unknown): Phase {
  if (!PHASES.includes(v as Phase)) throw bad('Phase is not one of the known phases.');
  return v as Phase;
}

/** The worker's state report (a WorkerState without lastSeen). */
export function parseWorkerReport(v: unknown): WorkerReport {
  if (!isObject(v)) throw bad('Worker state is missing.');
  if (!WORKER_STATES.includes(v.state as WorkerReport['state'])) throw bad('Worker state must be idle, busy or paused-cap.');
  if (v.jobId !== null && !isJobId(v.jobId)) throw bad('Worker jobId must be a job id or null.');
  if (typeof v.day !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(v.day)) throw bad('Worker day must be YYYY-MM-DD.');
  return {
    state: v.state as WorkerReport['state'],
    jobId: v.jobId as string | null,
    spentTodayUsd: requireNumber(v.spentTodayUsd, 'spentTodayUsd', 0, 100_000),
    committedTodayUsd: requireNumber(v.committedTodayUsd, 'committedTodayUsd', 0, 100_000),
    capUsd: requireNumber(v.capUsd, 'capUsd', 0, 100_000),
    day: v.day,
    version: cleanText(requireString(v.version, 'Worker version', 64), 64),
  };
}
