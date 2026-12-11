// fs driver: one JSON file (<DATA_DIR>/db.json) guarded by an in-process mutex. For local dev
// and tests; production uses the redis driver.

import { promises as fsp } from 'node:fs';
import path from 'node:path';
import { withLock } from '../mutex';
import type { Job, WorkerState } from '../types';
import type { Store, UpdateResult, ZSetName } from './types';

interface Db {
  jobs: Record<string, Job>;
  zsets: Record<ZSetName, Record<string, number>>;
  running: string[];
  worker: WorkerState | null;
  counters: Record<string, { n: number; expiresAt: number }>;
  markers: Record<string, number>; // key → expiresAtMs
  cache: Record<string, { value: string; expiresAt: number }>;
}

function emptyDb(): Db {
  return {
    jobs: {},
    zsets: { queue: {}, uploading: {}, expiring: {}, uploads: {} },
    running: [],
    worker: null,
    counters: {},
    markers: {},
    cache: {},
  };
}

function sortedMembers(z: Record<string, number>, min = -Infinity, max = Infinity): string[] {
  return Object.entries(z)
    .filter(([, s]) => s >= min && s <= max)
    .sort((a, b) => a[1] - b[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .map(([m]) => m);
}

export class FsStore implements Store {
  readonly kind = 'fs' as const;
  private readonly file: string;

  constructor(readonly dir: string) {
    this.file = path.join(dir, 'db.json');
  }

  private async load(): Promise<Db> {
    try {
      const text = await fsp.readFile(this.file, 'utf8');
      const db = JSON.parse(text) as Partial<Db>;
      const empty = emptyDb();
      // A db.json from an older version may lack newer sets (e.g. `uploads`): start them empty.
      return { ...empty, ...db, zsets: { ...empty.zsets, ...db.zsets } };
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return emptyDb();
      throw err;
    }
  }

  private async save(db: Db): Promise<void> {
    await fsp.mkdir(this.dir, { recursive: true });
    const tmp = `${this.file}.${process.pid}.tmp`;
    const text = JSON.stringify(db);
    await fsp.writeFile(tmp, text, 'utf8');
    try {
      await fsp.rename(tmp, this.file);
    } catch (err) {
      // Windows can refuse to replace a file another program briefly holds open.
      const code = (err as NodeJS.ErrnoException).code;
      if (code !== 'EPERM' && code !== 'EACCES' && code !== 'EBUSY') throw err;
      await fsp.writeFile(this.file, text, 'utf8');
      await fsp.rm(tmp, { force: true });
    }
  }

  /** Run `fn` on the db under the lock; persist when it returns `write: true`. */
  private async tx<T>(fn: (db: Db) => { value: T; write?: boolean }): Promise<T> {
    return withLock(`fs-store:${this.file}`, async () => {
      const db = await this.load();
      const { value, write } = fn(db);
      if (write) await this.save(db);
      return value;
    });
  }

  getJob(id: string) {
    return this.tx((db) => ({ value: db.jobs[id] ?? null }));
  }

  getJobs(ids: string[]) {
    return this.tx((db) => ({ value: ids.map((id) => db.jobs[id] ?? null) }));
  }

  putJob(job: Job) {
    return this.tx((db) => {
      db.jobs[job.id] = job;
      return { value: undefined, write: true };
    });
  }

  updateJob(id: string, mutate: (job: Job) => Job | null) {
    return this.tx<UpdateResult | null>((db) => {
      const cur = db.jobs[id];
      if (!cur) return { value: null };
      const next = mutate(structuredClone(cur));
      if (!next) return { value: { job: cur, changed: false } };
      db.jobs[id] = next;
      return { value: { job: next, changed: true }, write: true };
    });
  }

  zAdd(set: ZSetName, member: string, score: number) {
    return this.tx((db) => {
      db.zsets[set][member] = score;
      return { value: undefined, write: true };
    });
  }

  zRem(set: ZSetName, member: string) {
    return this.tx((db) => {
      if (!(member in db.zsets[set])) return { value: false };
      delete db.zsets[set][member];
      return { value: true, write: true };
    });
  }

  zRange(set: ZSetName) {
    return this.tx((db) => ({ value: sortedMembers(db.zsets[set]) }));
  }

  zRangeByScore(set: ZSetName, min: number, max: number) {
    return this.tx((db) => ({ value: sortedMembers(db.zsets[set], min, max) }));
  }

  zCount(set: ZSetName, min: number, max: number) {
    return this.tx((db) => ({ value: sortedMembers(db.zsets[set], min, max).length }));
  }

  zCard(set: ZSetName) {
    return this.tx((db) => ({ value: Object.keys(db.zsets[set]).length }));
  }

  reserveUpload(id: string, score: number, liveSince: number, max: number) {
    return this.tx((db) => {
      const live = Object.values(db.zsets.uploading).filter((s) => s >= liveSince).length;
      if (Object.keys(db.zsets.queue).length + live >= max) return { value: false };
      db.zsets.uploading[id] = score;
      return { value: true, write: true };
    });
  }

  runningAdd(id: string) {
    return this.tx((db) => {
      if (db.running.includes(id)) return { value: undefined };
      db.running.push(id);
      return { value: undefined, write: true };
    });
  }

  runningRemove(id: string) {
    return this.tx((db) => {
      if (!db.running.includes(id)) return { value: undefined };
      db.running = db.running.filter((x) => x !== id);
      return { value: undefined, write: true };
    });
  }

  runningList() {
    return this.tx((db) => ({ value: [...db.running] }));
  }

  getWorker() {
    return this.tx((db) => ({ value: db.worker }));
  }

  setWorker(worker: WorkerState) {
    return this.tx((db) => {
      db.worker = worker;
      return { value: undefined, write: true };
    });
  }

  incrCounter(key: string, ttlSeconds: number) {
    return this.tx((db) => {
      const now = Date.now();
      const cur = db.counters[key];
      const live = cur && cur.expiresAt > now ? cur : { n: 0, expiresAt: now + ttlSeconds * 1000 };
      live.n += 1;
      db.counters[key] = live;
      // Drop dead counters so the file does not grow forever.
      for (const [k, c] of Object.entries(db.counters)) if (c.expiresAt <= now) delete db.counters[k];
      return { value: live.n, write: true };
    });
  }

  getCounter(key: string) {
    return this.tx((db) => {
      const cur = db.counters[key];
      return { value: cur && cur.expiresAt > Date.now() ? cur.n : 0 };
    });
  }

  setMarker(key: string, ttlSeconds: number) {
    return this.tx((db) => {
      const now = Date.now();
      const exp = db.markers[key];
      if (exp !== undefined && exp > now) return { value: false };
      db.markers[key] = now + ttlSeconds * 1000;
      for (const [k, e] of Object.entries(db.markers)) if (e <= now) delete db.markers[k];
      return { value: true, write: true };
    });
  }

  clearMarker(key: string) {
    return this.tx((db) => {
      if (!(key in db.markers)) return { value: undefined };
      delete db.markers[key];
      return { value: undefined, write: true };
    });
  }

  getCached(key: string) {
    return this.tx((db) => {
      const e = db.cache[key];
      return { value: e && e.expiresAt > Date.now() ? e.value : null };
    });
  }

  setCached(key: string, value: string, ttlSeconds: number) {
    return this.tx((db) => {
      const now = Date.now();
      db.cache[key] = { value, expiresAt: now + ttlSeconds * 1000 };
      for (const [k, e] of Object.entries(db.cache)) if (e.expiresAt <= now) delete db.cache[k];
      return { value: undefined, write: true };
    });
  }

  delCached(key: string) {
    return this.tx((db) => {
      if (!(key in db.cache)) return { value: undefined };
      delete db.cache[key];
      return { value: undefined, write: true };
    });
  }
}
