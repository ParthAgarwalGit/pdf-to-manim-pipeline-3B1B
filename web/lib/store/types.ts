// The storage interface both drivers implement. It holds only primitives (a JSON record per
// job, sorted sets, one set, counters, markers). All job logic — claim, cancel, housekeeping —
// lives above it in lib/jobs.ts so the fs and redis drivers share it.

import type { Job, WorkerState } from '../types';

/** Sorted sets. queue/uploading: score = createdAtMs; expiring: score = expiresAtMs. */
export type ZSetName = 'queue' | 'uploading' | 'expiring';

export interface UpdateResult {
  job: Job;
  /** false when the mutator returned null (no write happened). */
  changed: boolean;
}

export interface Store {
  readonly kind: 'fs' | 'redis';

  getJob(id: string): Promise<Job | null>;
  /** Same order as `ids`; null for unknown ids. */
  getJobs(ids: string[]): Promise<(Job | null)[]>;
  /** Create or overwrite. */
  putJob(job: Job): Promise<void>;
  /**
   * Atomic read-modify-write. `mutate` gets the current job and returns the new one, or null
   * to leave it as is. It may run more than once (redis retries on a concurrent write), so it
   * must be pure. Returns null when the job does not exist.
   */
  updateJob(id: string, mutate: (job: Job) => Job | null): Promise<UpdateResult | null>;

  zAdd(set: ZSetName, member: string, score: number): Promise<void>;
  /** True only for the caller that actually removed the member (ZREM's return value). */
  zRem(set: ZSetName, member: string): Promise<boolean>;
  /** All members, lowest score first. */
  zRange(set: ZSetName): Promise<string[]>;
  /** Members with min <= score <= max, lowest score first. */
  zRangeByScore(set: ZSetName, min: number, max: number): Promise<string[]>;
  /** Count of members with min <= score <= max. */
  zCount(set: ZSetName, min: number, max: number): Promise<number>;
  zCard(set: ZSetName): Promise<number>;

  /** The SET of running job ids. */
  runningAdd(id: string): Promise<void>;
  runningRemove(id: string): Promise<void>;
  runningList(): Promise<string[]>;

  getWorker(): Promise<WorkerState | null>;
  setWorker(worker: WorkerState): Promise<void>;

  /** Increment a counter; the first increment starts its `ttlSeconds` window. Returns the new value. */
  incrCounter(key: string, ttlSeconds: number): Promise<number>;
  getCounter(key: string): Promise<number>;

  /** SET NX EX: true only for the first caller while the marker lives. */
  setMarker(key: string, ttlSeconds: number): Promise<boolean>;
}
