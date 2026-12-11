// redis driver (Upstash REST). Keys:
//   job:<id>     JSON string per job
//   queue        ZSET, score createdAtMs (queued jobs)
//   uploading    ZSET, score createdAtMs (jobs waiting for their PDF, or cancelled while waiting;
//                counted for 1 h)
//   running      SET of running job ids
//   worker       JSON WorkerState (heartbeat)
//   expiring     ZSET, score expiresAtMs (done jobs with a video)
//   uploads      ZSET, score = URL expiry (every input.pdf PUT URL issued; housekeeping sweeps)
//   <counter>    INCR + EXPIRE in one script (rate limits)
//   <marker>     SET NX EX (housekeeping, once per IST day; DEL after a failed run)
//   <cached>     SET EX (media:<id>: a done job's signed media URLs)

import { Redis } from '@upstash/redis';
import type { Job, WorkerState } from '../types';
import type { Store, UpdateResult, ZSetName } from './types';

/** Only the client methods this driver uses — the unit tests' in-memory fake implements these. */
export type RedisClient = Pick<
  Redis,
  | 'get'
  | 'set'
  | 'mget'
  | 'eval'
  | 'zadd'
  | 'zrem'
  | 'zrange'
  | 'zcount'
  | 'zcard'
  | 'sadd'
  | 'srem'
  | 'smembers'
  | 'del'
>;

/** Compare-and-set: write ARGV[2] only if the key still holds ARGV[1]. */
export const CAS_SCRIPT =
  "if redis.call('GET', KEYS[1]) == ARGV[1] then redis.call('SET', KEYS[1], ARGV[2]) return 1 end return 0";

/** INCR, and start the window (EXPIRE ARGV[1]) when the key is new. One script, so a dropped
 *  connection between the two can never leave a counter that never expires. */
export const INCR_SCRIPT =
  "local n = redis.call('INCR', KEYS[1]) if n == 1 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end return n";

/** Queue-full check and slot reservation in one step. KEYS: queue, uploading. ARGV: id, score,
 *  liveSince, max. ZADD the id to `uploading` only while queue + live uploading < max. */
export const RESERVE_SCRIPT =
  "if redis.call('ZCARD', KEYS[1]) + redis.call('ZCOUNT', KEYS[2], ARGV[3], '+inf') >= tonumber(ARGV[4]) then return 0 end " +
  "redis.call('ZADD', KEYS[2], ARGV[2], ARGV[1]) return 1";

const CAS_ATTEMPTS = 8;

export function redisEnv(): { url: string; token: string } | null {
  const url = process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL;
  const token = process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN;
  return url && token ? { url, token } : null;
}

export function createRedisClient(url: string, token: string): RedisClient {
  // Raw strings in and out: job JSON is parsed here, never auto-deserialized.
  return new Redis({ url, token, automaticDeserialization: false, enableTelemetry: false });
}

const jobKey = (id: string) => `job:${id}`;

type ScoreBound = number | '-inf' | '+inf';
const bound = (n: number): ScoreBound => (n === -Infinity ? '-inf' : n === Infinity ? '+inf' : n);

export class RedisStore implements Store {
  readonly kind = 'redis' as const;

  constructor(private readonly r: RedisClient) {}

  async getJob(id: string): Promise<Job | null> {
    const raw = await this.r.get<string>(jobKey(id));
    return raw === null ? null : (JSON.parse(raw) as Job);
  }

  async getJobs(ids: string[]): Promise<(Job | null)[]> {
    if (ids.length === 0) return [];
    const raws = await this.r.mget<(string | null)[]>(ids.map(jobKey));
    return raws.map((raw) => (raw === null || raw === undefined ? null : (JSON.parse(raw) as Job)));
  }

  async putJob(job: Job): Promise<void> {
    await this.r.set(jobKey(job.id), JSON.stringify(job));
  }

  async updateJob(id: string, mutate: (job: Job) => Job | null): Promise<UpdateResult | null> {
    const key = jobKey(id);
    for (let attempt = 0; attempt < CAS_ATTEMPTS; attempt++) {
      const raw = await this.r.get<string>(key);
      if (raw === null) return null;
      const cur = JSON.parse(raw) as Job;
      const next = mutate(JSON.parse(raw) as Job);
      if (!next) return { job: cur, changed: false };
      const ok = await this.r.eval<[string, string], number>(CAS_SCRIPT, [key], [raw, JSON.stringify(next)]);
      if (Number(ok) === 1) return { job: next, changed: true };
    }
    throw new Error(`Job ${id} kept changing during an update.`);
  }

  async zAdd(set: ZSetName, member: string, score: number): Promise<void> {
    await this.r.zadd(set, { score, member });
  }

  async zRem(set: ZSetName, member: string): Promise<boolean> {
    return (await this.r.zrem(set, member)) === 1;
  }

  zRange(set: ZSetName): Promise<string[]> {
    return this.r.zrange<string[]>(set, 0, -1);
  }

  zRangeByScore(set: ZSetName, min: number, max: number): Promise<string[]> {
    return this.r.zrange<string[]>(set, bound(min), bound(max), { byScore: true });
  }

  zCount(set: ZSetName, min: number, max: number): Promise<number> {
    return this.r.zcount(set, bound(min), bound(max));
  }

  zCard(set: ZSetName): Promise<number> {
    return this.r.zcard(set);
  }

  async reserveUpload(id: string, score: number, liveSince: number, max: number): Promise<boolean> {
    const res = await this.r.eval<[string, number, number, number], number>(
      RESERVE_SCRIPT,
      ['queue', 'uploading'],
      [id, score, liveSince, max],
    );
    return Number(res) === 1;
  }

  async runningAdd(id: string): Promise<void> {
    await this.r.sadd('running', id);
  }

  async runningRemove(id: string): Promise<void> {
    await this.r.srem('running', id);
  }

  runningList(): Promise<string[]> {
    return this.r.smembers<string[]>('running');
  }

  async getWorker(): Promise<WorkerState | null> {
    const raw = await this.r.get<string>('worker');
    return raw === null ? null : (JSON.parse(raw) as WorkerState);
  }

  async setWorker(worker: WorkerState): Promise<void> {
    await this.r.set('worker', JSON.stringify(worker));
  }

  async incrCounter(key: string, ttlSeconds: number): Promise<number> {
    return Number(await this.r.eval<[number], number>(INCR_SCRIPT, [key], [ttlSeconds]));
  }

  async getCounter(key: string): Promise<number> {
    const raw = await this.r.get<string>(key);
    const n = Number(raw ?? 0);
    return Number.isFinite(n) ? n : 0;
  }

  async setMarker(key: string, ttlSeconds: number): Promise<boolean> {
    const res = await this.r.set(key, '1', { nx: true, ex: ttlSeconds });
    return res === 'OK';
  }

  async clearMarker(key: string): Promise<void> {
    await this.r.del(key);
  }

  getCached(key: string): Promise<string | null> {
    return this.r.get<string>(key);
  }

  async setCached(key: string, value: string, ttlSeconds: number): Promise<void> {
    await this.r.set(key, value, { ex: ttlSeconds });
  }

  async delCached(key: string): Promise<void> {
    await this.r.del(key);
  }
}
