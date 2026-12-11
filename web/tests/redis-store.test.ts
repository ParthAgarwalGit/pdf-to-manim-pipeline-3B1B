// The redis driver against an in-memory fake of the Upstash client (no network), driven through
// the same job logic the routes use.

import type { Redis } from '@upstash/redis';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Backend } from '@/lib/backend';
import { blobPath, type Files, type PresignedPut } from '@/lib/files/types';
import { HttpError } from '@/lib/http';
import { cancelJob, claimJob, completeJob, createJob, getJobView, reportProgress, submitJob } from '@/lib/jobs';
import { CAS_SCRIPT, INCR_SCRIPT, type RedisClient, RedisStore, RESERVE_SCRIPT } from '@/lib/store/redis';
import { istDay } from '@/lib/time';
import type { Job } from '@/lib/types';
import { BRIEF, DEEP, freshEnv, workerReport } from './helpers';

type SetOpts = Parameters<Redis['set']>[2];

/** Just enough Redis semantics for the commands the driver uses. Records every command name. */
class FakeRedis implements RedisClient {
  readonly calls: string[] = [];
  readonly strings = new Map<string, { value: string; expiresAt: number | null }>();
  readonly zsets = new Map<string, Map<string, number>>();
  readonly sets = new Map<string, Set<string>>();
  /** Test hook: runs once right before the next EVAL (to simulate a concurrent writer). */
  beforeNextEval: (() => void) | null = null;
  /** Test hook: how many more commands reach Redis before the connection drops (null = never). */
  failAfter: number | null = null;

  private hit(command: string): void {
    if (this.failAfter !== null) {
      if (this.failAfter <= 0) throw new Error('fake redis: connection lost');
      this.failAfter--;
    }
    this.calls.push(command);
  }

  private str(key: string): string | null {
    const e = this.strings.get(key);
    if (!e) return null;
    if (e.expiresAt !== null && e.expiresAt <= Date.now()) {
      this.strings.delete(key);
      return null;
    }
    return e.value;
  }

  z(key: string): Map<string, number> {
    let z = this.zsets.get(key);
    if (!z) this.zsets.set(key, (z = new Map()));
    return z;
  }

  private s(key: string): Set<string> {
    let s = this.sets.get(key);
    if (!s) this.sets.set(key, (s = new Set()));
    return s;
  }

  private static score(v: unknown): number {
    if (v === '-inf') return -Infinity;
    if (v === '+inf') return Infinity;
    if (typeof v === 'string' && v.startsWith('(')) throw new Error('exclusive bounds not faked');
    return Number(v);
  }

  private sorted(key: string, min = -Infinity, max = Infinity): string[] {
    return [...this.z(key).entries()]
      .filter(([, s]) => s >= min && s <= max)
      .sort((a, b) => a[1] - b[1] || (a[0] < b[0] ? -1 : 1))
      .map(([m]) => m);
  }

  async get<TData>(key: string): Promise<TData | null> {
    this.hit('get');
    return this.str(key) as TData | null;
  }

  async set<TData>(key: string, value: TData, opts?: SetOpts): Promise<'OK' | TData | null> {
    this.hit('set');
    const o = (opts ?? {}) as { nx?: boolean; ex?: number };
    if (o.nx && this.str(key) !== null) return null;
    const expiresAt = o.ex ? Date.now() + o.ex * 1000 : null;
    this.strings.set(key, { value: String(value), expiresAt });
    return 'OK';
  }

  async del(...args: Parameters<Redis['del']>): Promise<number> {
    this.hit('del');
    let n = 0;
    for (const k of args as string[]) if (this.str(k) !== null && this.strings.delete(k)) n++;
    return n;
  }

  async mget<TData extends unknown[]>(...args: Parameters<Redis['mget']>): Promise<TData> {
    this.hit('mget');
    const keys = (Array.isArray(args[0]) ? args[0] : args) as string[];
    return keys.map((k) => this.str(k)) as TData;
  }

  async eval<TArgs extends unknown[], TData = unknown>(script: string, keys: string[], args: TArgs): Promise<TData> {
    this.hit('eval');
    const hook = this.beforeNextEval;
    this.beforeNextEval = null;
    hook?.();
    if (script === INCR_SCRIPT) {
      const cur = this.str(keys[0]);
      const n = Number(cur ?? 0) + 1;
      const kept = cur === null ? null : this.strings.get(keys[0])!.expiresAt;
      this.strings.set(keys[0], { value: String(n), expiresAt: n === 1 ? Date.now() + Number(args[0]) * 1000 : kept });
      return n as TData;
    }
    if (script === RESERVE_SCRIPT) {
      const [member, score, liveSince, max] = args as unknown as [string, number, number, number];
      if (this.z(keys[0]).size + this.sorted(keys[1], Number(liveSince)).length >= Number(max)) return 0 as TData;
      this.z(keys[1]).set(member, Number(score));
      return 1 as TData;
    }
    if (script !== CAS_SCRIPT) throw new Error('unexpected script');
    const [expected, next] = args as unknown as [string, string];
    if (this.str(keys[0]) !== expected) return 0 as TData;
    this.strings.set(keys[0], { value: next, expiresAt: null });
    return 1 as TData;
  }

  async zadd(...args: Parameters<Redis['zadd']>): Promise<number | null> {
    this.hit('zadd');
    const [key, sm] = args as [string, { score: number; member: string }];
    const z = this.z(key);
    const added = z.has(sm.member) ? 0 : 1;
    z.set(sm.member, sm.score);
    return added;
  }

  async zrem<TData>(key: string, ...members: TData[]): Promise<number> {
    this.hit('zrem');
    let n = 0;
    for (const m of members) if (this.z(key).delete(String(m))) n++;
    return n;
  }

  async zrange<TData extends unknown[]>(...args: Parameters<Redis['zrange']>): Promise<TData> {
    this.hit('zrange');
    const [key, min, max, opts] = args as [string, unknown, unknown, { byScore?: boolean } | undefined];
    if (opts?.byScore) return this.sorted(key, FakeRedis.score(min), FakeRedis.score(max)) as TData;
    const all = this.sorted(key);
    const start = Number(min);
    const stop = Number(max) < 0 ? all.length + Number(max) : Number(max);
    return all.slice(start, stop + 1) as TData;
  }

  async zcount(...args: Parameters<Redis['zcount']>): Promise<number> {
    this.hit('zcount');
    const [key, min, max] = args;
    return this.sorted(key, FakeRedis.score(min), FakeRedis.score(max)).length;
  }

  async zcard(key: string): Promise<number> {
    this.hit('zcard');
    return this.z(key).size;
  }

  async sadd<TData>(key: string, member: TData, ...members: TData[]): Promise<number> {
    this.hit('sadd');
    let n = 0;
    for (const m of [member, ...members]) {
      if (!this.s(key).has(String(m))) n++;
      this.s(key).add(String(m));
    }
    return n;
  }

  async srem<TData>(key: string, ...members: TData[]): Promise<number> {
    this.hit('srem');
    let n = 0;
    for (const m of members) if (this.s(key).delete(String(m))) n++;
    return n;
  }

  async smembers<TData extends unknown[] = string[]>(key: string): Promise<TData> {
    this.hit('smembers');
    return [...this.s(key)] as TData;
  }

  // INCR and EXPIRE: the driver no longer sends these (INCR_SCRIPT does both in one EVAL); they
  // stay so the dropped-connection test below can also run against the old two-command version.
  async incr(key: string): Promise<number> {
    this.hit('incr');
    const e = this.strings.get(key);
    const n = Number(this.str(key) ?? 0) + 1;
    this.strings.set(key, { value: String(n), expiresAt: e && this.str(key) !== null ? e.expiresAt : null });
    return n;
  }

  async expire(...args: Parameters<Redis['expire']>): Promise<0 | 1> {
    this.hit('expire');
    const [key, seconds] = args;
    const e = this.strings.get(key);
    if (!e) return 0;
    e.expiresAt = Date.now() + seconds * 1000;
    return 1;
  }
}

/** Files in memory: "uploads" are simulated by putting sizes in the map. */
class MemFiles implements Files {
  readonly kind = 'blob' as const;
  readonly sizes = new Map<string, number>();
  async presignPut(pathname: string, c: { contentType: string }): Promise<PresignedPut> {
    return { url: `mem://${pathname}?put`, method: 'PUT', headers: { 'content-type': c.contentType } };
  }
  async presignGet(pathname: string): Promise<string> {
    return `mem://${pathname}?get`;
  }
  async head(pathname: string) {
    const size = this.sizes.get(pathname);
    return size === undefined ? null : { size };
  }
  async del(pathnames: string[]) {
    for (const p of pathnames) this.sizes.delete(p);
  }
}

let redis: FakeRedis;
let files: MemFiles;
let b: Backend;
const BASE = 'https://studio.example';

beforeEach(() => {
  freshEnv();
  redis = new FakeRedis();
  files = new MemFiles();
  b = { kind: 'cloud', store: new RedisStore(redis), files };
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

async function queued(options = BRIEF): Promise<Job> {
  const { job } = await createJob(b, { fileName: 'x.pdf', bytes: 100, options }, BASE);
  files.sizes.set(blobPath(job.id, 'input.pdf'), 100);
  return submitJob(b, job.id);
}

const tick = () => new Promise((r) => setTimeout(r, 3));

describe('6. redis driver', () => {
  it('stores jobs as JSON under job:<id> and indexes them in the queue ZSET', async () => {
    const job = await queued();
    expect(JSON.parse(redis.strings.get(`job:${job.id}`)!.value)).toMatchObject({ id: job.id, status: 'queued' });
    expect([...redis.z('queue').keys()]).toEqual([job.id]);
    expect(redis.z('uploading').size).toBe(0);
  });

  it('claim: oldest job that fits the budget; ZREM decides the single winner', async () => {
    const deep = await queued(DEEP);
    await tick();
    const brief = await queued(BRIEF);
    expect((await claimJob(b, workerReport(), 3, BASE)).job).toBeNull();
    const got = await claimJob(b, workerReport(), 10, BASE);
    expect(got.job?.id).toBe(brief.id);
    expect(got.job?.status).toBe('running');
    expect(got.pdfUrl).toBe(`mem://jobs/${brief.id}/input.pdf?get`);
    expect(redis.sets.get('running')?.has(brief.id)).toBe(true);
    expect([...redis.z('queue').keys()]).toEqual([deep.id]);

    const results = await Promise.all([1, 2, 3].map(() => claimJob(b, workerReport(), 30, BASE)));
    const winners = results.filter((r) => r.job);
    expect(winners).toHaveLength(1);
    expect(winners[0].job?.id).toBe(deep.id);
    expect(winners[0].job?.attempts).toBe(1);
  });

  it('an idle claim is 3 commands: SET worker, SET NX EX marker, ZRANGE queue', async () => {
    await claimJob(b, workerReport(), 30, BASE); // first of the day: runs housekeeping
    redis.calls.length = 0;
    expect(await claimJob(b, workerReport(), 30, BASE)).toEqual({ job: null, pdfUrl: null });
    expect(redis.calls).toEqual(['set', 'set', 'zrange']);
    expect(JSON.parse(redis.strings.get('worker')!.value)).toMatchObject({ state: 'idle', lastSeen: expect.any(String) });
  });

  it('cancel: the ZREM winner cancels; when a claimer already removed it, cancel only flags it', async () => {
    const a = await queued();
    const cancelled = await cancelJob(b, a.id);
    expect(cancelled.status).toBe('cancelled');
    expect(redis.z('queue').has(a.id)).toBe(false);
    expect(files.sizes.has(blobPath(a.id, 'input.pdf'))).toBe(false);

    // Simulate a claimer that has won ZREM but not yet written 'running'.
    const c = await queued();
    expect(await b.store.zRem('queue', c.id)).toBe(true);
    const flagged = await cancelJob(b, c.id);
    expect(flagged.status).toBe('queued');
    expect(flagged.cancelRequested).toBe(true);
  });

  it('a cancel landing between a progress read and write is not lost (compare-and-set)', async () => {
    const job = await queued();
    await claimJob(b, workerReport(), 30, BASE);
    redis.beforeNextEval = () => {
      const raw = redis.strings.get(`job:${job.id}`)!;
      raw.value = JSON.stringify({ ...JSON.parse(raw.value), cancelRequested: true });
    };
    expect(await reportProgress(b, job.id, { phase: 'rendering', costUsd: 1 })).toEqual({ cancelRequested: true });
    const stored = JSON.parse(redis.strings.get(`job:${job.id}`)!.value) as Job;
    expect(stored).toMatchObject({ cancelRequested: true, phase: 'rendering', costUsd: 1 });
  });

  it('queue-full counts queued + uploading, and uploading entries age out after 1 h', async () => {
    freshEnv({ MAX_QUEUED: '3' });
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-06-01T09:00:00Z'));
    await queued();
    await createJob(b, { fileName: 'u1.pdf', bytes: 10, options: BRIEF }, BASE);
    await createJob(b, { fileName: 'u2.pdf', bytes: 10, options: BRIEF }, BASE);
    await expect(createJob(b, { fileName: 'u3.pdf', bytes: 10, options: BRIEF }, BASE)).rejects.toMatchObject({
      status: 429,
    } satisfies Partial<HttpError>);
    vi.setSystemTime(new Date('2026-06-01T10:00:01Z'));
    const { job } = await createJob(b, { fileName: 'u4.pdf', bytes: 10, options: BRIEF }, BASE);
    expect(job.status).toBe('uploading');
  });

  it('MAX_QUEUED+3 parallel creates: the check and the reservation are one EVAL, so exactly MAX_QUEUED win', async () => {
    freshEnv({ MAX_QUEUED: '3' });
    const results = await Promise.allSettled(
      Array.from({ length: 3 + 3 }, (_, i) => createJob(b, { fileName: `p${i}.pdf`, bytes: 10, options: BRIEF }, BASE)),
    );
    expect(results.filter((r) => r.status === 'fulfilled')).toHaveLength(3);
    expect(results.filter((r) => r.status === 'rejected').map((r) => (r.reason as HttpError).status)).toEqual([429, 429, 429]);
    expect(redis.z('uploading').size).toBe(3);
  });

  it('housekeeping is gated by hk:<IST day> (SET NX EX) and expires due videos', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-07-01T12:00:00+05:30'));
    const job = await queued();
    await claimJob(b, workerReport(), 30, BASE);
    files.sizes.set(blobPath(job.id, 'video.mp4'), 64);
    files.sizes.set(blobPath(job.id, 'poster.jpg'), 8);
    const done = await completeJob(b, job.id, {
      costUsd: 3,
      video: { bytes: 64, seconds: 10, width: 1280, height: 720 },
      poster: true,
      report: { runStatus: 'SUCCESS', scenesTotal: 2, scenesOk: 2, message: null },
    });
    expect(redis.z('expiring').get(job.id)).toBe(Date.parse(done.expiresAt!));
    const view = await getJobView(b, job.id, BASE);
    expect(view.media).toEqual({
      videoUrl: `mem://jobs/${job.id}/video.mp4?get`,
      posterUrl: `mem://jobs/${job.id}/poster.jpg?get`,
    });
    expect(redis.strings.get(`media:${job.id}`)?.expiresAt).toBe(Date.now() + 5 * 3600 * 1000);

    vi.setSystemTime(new Date('2026-07-15T12:00:01+05:30'));
    redis.calls.length = 0;
    await claimJob(b, workerReport(), 30, BASE);
    const day = istDay();
    expect(day).toBe('2026-07-15');
    const marker = redis.strings.get(`hk:${day}`);
    expect(marker?.expiresAt).toBeGreaterThan(Date.now());
    expect((await b.store.getJob(job.id))?.status).toBe('expired');
    expect(files.sizes.size).toBe(0);
    expect(redis.z('expiring').size).toBe(0);
    expect(redis.z('uploads').size).toBe(0); // its input URL died long ago: swept
    expect(redis.strings.has(`media:${job.id}`)).toBe(false);

    // Same IST day again: the marker exists, so no housekeeping commands run.
    redis.calls.length = 0;
    await claimJob(b, workerReport(), 30, BASE);
    expect(redis.calls).toEqual(['set', 'set', 'zrange']);
  });

  it('a housekeeping run that throws is retried by the next claim, and the claim still answers', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-07-01T12:00:00+05:30'));
    const job = await queued();
    await claimJob(b, workerReport(), 30, BASE);
    files.sizes.set(blobPath(job.id, 'video.mp4'), 64);
    const video = { bytes: 64, seconds: 10, width: 1280, height: 720 };
    await completeJob(b, job.id, { costUsd: 1, video, poster: false, report: null });

    vi.setSystemTime(new Date('2026-07-15T12:00:01+05:30')); // the video is due
    const log = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(files, 'del').mockRejectedValueOnce(new Error('blob: service unavailable'));
    expect(await claimJob(b, workerReport(), 30, BASE)).toEqual({ job: null, pdfUrl: null });
    expect(log).toHaveBeenCalledWith(expect.stringContaining('housekeeping failed'), expect.any(Error));
    expect(files.sizes.has(blobPath(job.id, 'video.mp4'))).toBe(true);
    expect(redis.strings.has(`hk:${istDay()}`)).toBe(false); // the day was given back

    await claimJob(b, workerReport(), 30, BASE);
    expect(files.sizes.size).toBe(0);
    expect((await b.store.getJob(job.id))?.status).toBe('expired');
    expect(redis.z('expiring').size).toBe(0);
    expect(redis.strings.has(`hk:${istDay()}`)).toBe(true);
  });

  it('rate-limit counters expire with their window', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-08-01T00:00:00Z'));
    expect(await b.store.incrCounter('rl:x', 900)).toBe(1);
    expect(await b.store.incrCounter('rl:x', 900)).toBe(2);
    expect(await b.store.getCounter('rl:x')).toBe(2);
    vi.setSystemTime(new Date('2026-08-01T00:15:01Z'));
    expect(await b.store.getCounter('rl:x')).toBe(0);
  });

  it('a counter keeps its window when the connection drops mid-increment', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-08-02T00:00:00Z'));
    redis.failAfter = 1; // one command reaches Redis, then the connection drops
    await b.store.incrCounter('rl:y', 900).catch(() => {});
    redis.failAfter = null;
    expect(await b.store.incrCounter('rl:y', 900)).toBe(2);
    vi.setSystemTime(new Date('2026-08-02T00:15:01Z'));
    expect(await b.store.getCounter('rl:y')).toBe(0);
  });
});
