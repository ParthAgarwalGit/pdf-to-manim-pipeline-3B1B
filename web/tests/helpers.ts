// Test helpers: a fresh fs-driver environment per test and thin wrappers that call the route
// handlers directly with Request objects (no server).

import { createHash } from 'node:crypto';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import * as devFilesRoute from '@/app/api/dev-files/[...path]/route';
import * as cancelRoute from '@/app/api/jobs/[id]/cancel/route';
import * as jobRoute from '@/app/api/jobs/[id]/route';
import * as submitRoute from '@/app/api/jobs/[id]/submit/route';
import * as jobsRoute from '@/app/api/jobs/route';
import * as sessionRoute from '@/app/api/session/route';
import * as statusRoute from '@/app/api/status/route';
import * as claimRoute from '@/app/api/worker/claim/route';
import * as heartbeatRoute from '@/app/api/worker/heartbeat/route';
import * as completeRoute from '@/app/api/worker/jobs/[id]/complete/route';
import * as failRoute from '@/app/api/worker/jobs/[id]/fail/route';
import * as progressRoute from '@/app/api/worker/jobs/[id]/progress/route';
import * as releaseRoute from '@/app/api/worker/jobs/[id]/release-input/route';
import * as workerJobRoute from '@/app/api/worker/jobs/[id]/route';
import * as uploadRoute from '@/app/api/worker/jobs/[id]/upload/route';
import * as workerJobsRoute from '@/app/api/worker/jobs/route';
import { istDay } from '@/lib/time';
import type { JobOptions, WorkerReport } from '@/lib/types';

export const BASE = 'http://localhost:3000';
export const ACCESS_CODE = 'correct horse battery';
export const WORKER_TOKEN = 'worker-token-for-tests';

const ENV_KEYS = [
  'STORE',
  'DATA_DIR',
  'ACCESS_CODE',
  'ACCESS_CODE_SHA256',
  'WORKER_TOKEN_SHA256',
  'PUBLIC_URL',
  'MAX_PDF_MB',
  'MAX_QUEUED',
  'VIDEO_RETENTION_DAYS',
  'DAILY_CAP_USD',
  'BRIEF_BUDGET_USD',
  'DEEP_BUDGET_USD',
  'KV_REST_API_URL',
  'KV_REST_API_TOKEN',
  'UPSTASH_REDIS_REST_URL',
  'UPSTASH_REDIS_REST_TOKEN',
  'BLOB_READ_WRITE_TOKEN',
];

const tempDirs: string[] = [];

export function sha256Hex(s: string): string {
  return createHash('sha256').update(s).digest('hex');
}

/** A clean env on the fs drivers in a new temp data dir. */
export function freshEnv(overrides: Record<string, string | undefined> = {}): string {
  const dir = mkdtempSync(path.join(tmpdir(), 'studio-test-'));
  tempDirs.push(dir);
  for (const k of ENV_KEYS) delete process.env[k];
  const env: Record<string, string | undefined> = {
    STORE: 'fs',
    DATA_DIR: dir,
    ACCESS_CODE,
    WORKER_TOKEN_SHA256: sha256Hex(WORKER_TOKEN),
    ...overrides,
  };
  for (const [k, v] of Object.entries(env)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  return dir;
}

export function removeTempDirs(): void {
  for (const d of tempDirs.splice(0)) rmSync(d, { recursive: true, force: true });
}

type ReqOpts = {
  body?: unknown;
  raw?: BodyInit;
  cookie?: string;
  bearer?: string;
  headers?: Record<string, string>;
};

export function makeReq(method: string, url: string, o: ReqOpts = {}): Request {
  const headers = new Headers(o.headers);
  if (o.cookie) headers.set('cookie', `studio=${o.cookie}`);
  if (o.bearer) headers.set('authorization', `Bearer ${o.bearer}`);
  let body: BodyInit | undefined;
  if (o.body !== undefined) {
    body = JSON.stringify(o.body);
    headers.set('content-type', 'application/json');
  } else if (o.raw !== undefined) {
    body = o.raw;
  }
  return new Request(url.startsWith('http') ? url : BASE + url, { method, headers, body });
}

export const params = <T>(p: T) => ({ params: Promise.resolve(p) });

/** Call the dev-files handler as if fetching one of its absolute signed URLs. */
export function devFetch(
  url: string,
  init: { method?: 'GET' | 'PUT' | 'HEAD'; headers?: Record<string, string>; body?: BodyInit } = {},
): Promise<Response> {
  const u = new URL(url);
  const prefix = '/api/dev-files/';
  if (!u.pathname.startsWith(prefix)) throw new Error(`not a dev-files URL: ${url}`);
  const segs = u.pathname.slice(prefix.length).split('/').map(decodeURIComponent);
  const method = init.method ?? 'GET';
  const req = new Request(url, { method, headers: init.headers, body: init.body });
  const handler = { GET: devFilesRoute.GET, PUT: devFilesRoute.PUT, HEAD: devFilesRoute.HEAD }[method];
  return handler(req, params({ path: segs }));
}

export async function login(code = ACCESS_CODE, ip?: string): Promise<{ res: Response; cookie: string | null }> {
  const headers = ip ? { 'x-forwarded-for': ip } : undefined;
  const res = await sessionRoute.POST(makeReq('POST', '/api/session', { body: { code }, headers }));
  const setCookie = res.headers.get('set-cookie');
  const m = setCookie ? /^studio=([^;]+)/.exec(setCookie) : null;
  return { res, cookie: m ? m[1] : null };
}

export async function session(): Promise<string> {
  const { cookie } = await login();
  if (!cookie) throw new Error('login failed');
  return cookie;
}

export const BRIEF: JobOptions = {
  mode: 'brief',
  voice: 'female',
  presenter: false,
  objectShots: false,
  audience: 'undergraduate',
  targetMinutes: 5,
};

export const DEEP: JobOptions = {
  mode: 'deep',
  voice: 'male',
  presenter: true,
  objectShots: true,
  audience: 'graduate',
  targetMinutes: 20,
};

export function workerReport(over: Partial<WorkerReport> = {}): WorkerReport {
  return {
    state: 'idle',
    jobId: null,
    spentTodayUsd: 0,
    committedTodayUsd: 0,
    capUsd: 60,
    day: istDay(),
    version: 'test-1',
    ...over,
  };
}

/** In-memory bytes (the repo ignores *.pdf / *.mp4, so no fixtures on disk). */
export const PDF_BYTES = new TextEncoder().encode('%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer\n%%EOF\n');
export const MP4_BYTES = new Uint8Array(Array.from({ length: 64 }, (_, i) => (i * 7 + 3) % 256));
export const JPG_BYTES = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 4, 0xff, 0xd9]);

/** User-side API bound to a session cookie. */
export function userApi(cookie: string | undefined) {
  const id = (jobId: string) => params({ id: jobId });
  return {
    status: () => statusRoute.GET(makeReq('GET', '/api/status', { cookie })),
    create: (body: unknown) => jobsRoute.POST(makeReq('POST', '/api/jobs', { cookie, body })),
    list: (ids: string) => jobsRoute.GET(makeReq('GET', `/api/jobs?ids=${ids}`, { cookie })),
    get: (jobId: string) => jobRoute.GET(makeReq('GET', `/api/jobs/${jobId}`, { cookie }), id(jobId)),
    submit: (jobId: string) => submitRoute.POST(makeReq('POST', `/api/jobs/${jobId}/submit`, { cookie }), id(jobId)),
    cancel: (jobId: string) => cancelRoute.POST(makeReq('POST', `/api/jobs/${jobId}/cancel`, { cookie }), id(jobId)),
  };
}

/** Worker-side API bound to a bearer token (null = send no Authorization header). */
export function workerApi(token: string | null = WORKER_TOKEN) {
  const bearer = token ?? undefined;
  const id = (jobId: string) => params({ id: jobId });
  const post = (p: string, body?: unknown) => makeReq('POST', p, { bearer, body });
  return {
    claim: (maxBudgetUsd: number, worker = workerReport()) =>
      claimRoute.POST(post('/api/worker/claim', { worker, maxBudgetUsd })),
    heartbeat: (worker = workerReport()) => heartbeatRoute.POST(post('/api/worker/heartbeat', { worker })),
    running: () => workerJobsRoute.GET(makeReq('GET', '/api/worker/jobs?status=running', { bearer })),
    job: (jobId: string) => workerJobRoute.GET(makeReq('GET', `/api/worker/jobs/${jobId}`, { bearer }), id(jobId)),
    progress: (jobId: string, body: unknown) =>
      progressRoute.POST(post(`/api/worker/jobs/${jobId}/progress`, body), id(jobId)),
    releaseInput: (jobId: string) => releaseRoute.POST(post(`/api/worker/jobs/${jobId}/release-input`), id(jobId)),
    upload: (jobId: string, body: unknown) => uploadRoute.POST(post(`/api/worker/jobs/${jobId}/upload`, body), id(jobId)),
    complete: (jobId: string, body: unknown) =>
      completeRoute.POST(post(`/api/worker/jobs/${jobId}/complete`, body), id(jobId)),
    fail: (jobId: string, body: unknown) => failRoute.POST(post(`/api/worker/jobs/${jobId}/fail`, body), id(jobId)),
  };
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function body(res: Response): Promise<any> {
  return res.json();
}
