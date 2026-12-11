// Pure client helpers: the saved job list, formatters, the phase list and access helpers.

import { describe, expect, it } from 'vitest';
import { accessErrorMessage, safeNextPath } from '@/lib/client/access';
import { ApiError, UploadError, validatePdf } from '@/lib/client/api';
import {
  formatBudget,
  formatBytes,
  formatClock,
  formatDuration,
  formatRelative,
  formatUsd,
} from '@/lib/client/format';
import {
  addJobId,
  forgetJobId,
  JOB_LIST_KEY,
  MAX_SAVED_JOBS,
  parseJobList,
  readJobList,
  rememberJobId,
  removeJobId,
} from '@/lib/client/job-list';
import {
  createErrorMessage,
  DEFAULT_OPTIONS,
  FALLBACK_LIMITS,
  lengthToValue,
  modeBudget,
  uploadErrorMessage,
  uploadUrlUsable,
  valueToLength,
  withMode,
} from '@/lib/client/new-video';
import { phaseSteps, phaseStepStates } from '@/lib/client/phases';

const B32 = 'abcdefghijklmnopqrstuvwxyz234567';
const id = (n: number) => `j${'a'.repeat(18)}${B32[Math.floor(n / 32) % 32]}${B32[n % 32]}`;

function fakeStorage() {
  const m = new Map<string, string>();
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), m };
}

describe('saved job list', () => {
  const a = 'jaaaaaaaaaaaaaaaaaaaa';
  const b = 'jbbbbbbbbbbbbbbbbbbbb';

  it('parses only well-formed, unique ids', () => {
    expect(parseJobList(null)).toEqual([]);
    expect(parseJobList('not json')).toEqual([]);
    expect(parseJobList('{"a":1}')).toEqual([]);
    expect(parseJobList(JSON.stringify([a, 'bad', a, 7, b]))).toEqual([a, b]);
  });

  it('adds to the front, dedupes and caps at 50', () => {
    expect(addJobId([a, b], b)).toEqual([b, a]);
    expect(addJobId([a], 'nope')).toEqual([a]);
    const many = Array.from({ length: 60 }, (_, i) => id(i + 1));
    expect(new Set(many).size).toBe(60);
    const capped = addJobId(many, a);
    expect(capped).toHaveLength(MAX_SAVED_JOBS);
    expect(capped[0]).toBe(a);
  });

  it('removes an id', () => {
    expect(removeJobId([a, b], a)).toEqual([b]);
    expect(removeJobId([a], b)).toEqual([a]);
  });

  it('reads and writes through storage', () => {
    const s = fakeStorage();
    rememberJobId(s, a);
    rememberJobId(s, b);
    rememberJobId(s, a);
    expect(readJobList(s)).toEqual([a, b]);
    expect(JSON.parse(s.m.get(JOB_LIST_KEY)!)).toEqual([a, b]);
    expect(forgetJobId(s, a)).toEqual([b]);
  });
});

describe('formatters', () => {
  it('formats money', () => {
    expect(formatUsd(1.2)).toBe('$1.20');
    expect(formatUsd(0)).toBe('$0.00');
    expect(formatUsd(0.001)).toBe('<$0.01');
    expect(formatUsd(null)).toBe('—');
    expect(formatBudget(4)).toBe('$4');
    expect(formatBudget(30)).toBe('$30');
    expect(formatBudget(4.5)).toBe('$4.50');
  });

  it('formats sizes and durations', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2048)).toBe('2 KB');
    expect(formatBytes(40 * 1024 * 1024)).toBe('40.0 MB');
    expect(formatDuration(45)).toBe('45s');
    expect(formatDuration(245)).toBe('4m 05s');
    expect(formatDuration(3720)).toBe('1h 02m');
    expect(formatClock(245)).toBe('4:05');
    expect(formatClock(3723)).toBe('1:02:03');
  });

  it('formats relative times', () => {
    const now = Date.parse('2026-12-11T12:00:00Z');
    expect(formatRelative(now - 10_000, now)).toBe('just now');
    expect(formatRelative(now - 5 * 60_000, now)).toBe('5m ago');
    expect(formatRelative('2026-12-11T09:00:00Z', now)).toBe('3h ago');
    expect(formatRelative(now - 2 * 86_400_000, now)).toBe('2d ago');
    expect(formatRelative(now + 5 * 60_000, now)).toBe('in 5m');
    expect(formatRelative('garbage', now)).toBe('—');
  });
});

describe('phase list', () => {
  it('includes presenter only when on', () => {
    expect(phaseSteps(false)).toEqual([
      'starting', 'reading', 'planning', 'writing', 'voicing', 'animating', 'rendering', 'finishing', 'uploading',
    ]);
    expect(phaseSteps(true)).toContain('presenter');
    expect(phaseSteps(true).indexOf('presenter')).toBe(phaseSteps(true).indexOf('rendering') + 1);
  });

  it('marks done / current / upcoming', () => {
    const states = phaseStepStates(false, 'writing').map((s) => s.state);
    expect(states.slice(0, 4)).toEqual(['done', 'done', 'done', 'current']);
    expect(states.slice(4).every((s) => s === 'upcoming')).toBe(true);
  });
});

describe('access helpers', () => {
  it('only allows same-site next paths', () => {
    expect(safeNextPath('/jobs/x')).toBe('/jobs/x');
    for (const bad of ['//evil.com', '/\\evil.com', 'https://evil.com', '/\t/evil.com', undefined, ['/a']]) {
      expect(safeNextPath(bad as string)).toBe('/studio');
    }
  });

  it('maps statuses to copy', () => {
    expect(accessErrorMessage(401)).toBe("That code isn't right.");
    expect(accessErrorMessage(429)).toBe('Too many tries. Wait 15 minutes.');
    expect(accessErrorMessage(503)).toBe("The studio isn't set up yet.");
  });

  it('validates PDFs', () => {
    expect(validatePdf({ name: 'a.pdf', type: 'application/pdf', size: 10 }, 40)).toBeNull();
    expect(validatePdf({ name: 'a.png', type: 'image/png', size: 10 }, 40)).toBe('Choose a PDF file.');
    expect(validatePdf({ name: 'a.pdf', type: '', size: 0 }, 40)).toBe('This file is empty.');
    expect(validatePdf({ name: 'a.pdf', type: '', size: 41 * 1024 * 1024 }, 40)).toMatch(/limit is 40 MB/);
  });
});

describe('new-video form helpers', () => {
  it('resets the length to Auto when the mode changes', () => {
    const brief5 = { ...DEFAULT_OPTIONS, targetMinutes: 5 };
    expect(withMode(brief5, 'brief')).toBe(brief5);
    expect(withMode(brief5, 'deep')).toEqual({ ...brief5, mode: 'deep', targetMinutes: null });
  });

  it('maps length values through the mode allowlist', () => {
    expect(lengthToValue(null)).toBe('auto');
    expect(lengthToValue(8)).toBe('8');
    expect(valueToLength('brief', '8')).toBe(8);
    expect(valueToLength('brief', '20')).toBeNull(); // a deep length is not a brief one
    expect(valueToLength('deep', 'auto')).toBeNull();
  });

  it('uses each mode budget and reuses an upload link for under an hour', () => {
    expect(modeBudget(FALLBACK_LIMITS, 'brief')).toBe(4);
    expect(modeBudget(FALLBACK_LIMITS, 'deep')).toBe(30);
    expect(uploadUrlUsable(0, 10 * 60_000)).toBe(true);
    expect(uploadUrlUsable(0, 55 * 60_000)).toBe(false);
  });

  it('words create and upload failures', () => {
    expect(createErrorMessage(new ApiError(429, 'The queue is full right now. Please try again later.'))).toBe(
      'The queue is full right now. Try again later.',
    );
    expect(createErrorMessage(new ApiError(413, 'The PDF is larger than 40 MB.'))).toBe('The PDF is larger than 40 MB.');
    expect(uploadErrorMessage(new UploadError(403, 'The upload link has expired.'))).toMatch(/expired/);
    expect(uploadErrorMessage(new Error('boom'))).toBe('Something went wrong. Try again.');
  });
});
