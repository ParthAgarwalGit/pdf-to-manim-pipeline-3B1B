// Driver choice. STORE=fs|cloud picks explicitly. Unset: cloud when the Redis env and
// BLOB_READ_WRITE_TOKEN are present, else fs — except in production, where routes answer 503.

import { dataDir } from './datadir';
import { BlobFiles } from './files/blob';
import { FsFiles } from './files/fs';
import type { Files } from './files/types';
import { HttpError } from './http';
import { FsStore } from './store/fs';
import { createRedisClient, redisEnv, RedisStore } from './store/redis';
import type { Store } from './store/types';

export interface Backend {
  kind: 'fs' | 'cloud';
  store: Store;
  files: Files;
}

type Choice = { kind: 'fs'; dir: string } | { kind: 'cloud'; url: string; token: string } | null;

function choose(): Choice {
  const want = process.env.STORE?.trim().toLowerCase();
  const redis = redisEnv();
  const blob = Boolean(process.env.BLOB_READ_WRITE_TOKEN);
  if (want === 'fs') return { kind: 'fs', dir: dataDir() };
  if (want === 'cloud') return redis && blob ? { kind: 'cloud', ...redis } : null;
  if (want) return null; // an unknown STORE value is a misconfiguration
  if (redis && blob) return { kind: 'cloud', ...redis };
  if (process.env.NODE_ENV === 'production') return null;
  return { kind: 'fs', dir: dataDir() };
}

const g = globalThis as typeof globalThis & { __studioBackends?: Map<string, Backend> };

/** The configured backend, or null when storage is not configured. */
export function tryBackend(): Backend | null {
  const c = choose();
  if (!c) return null;
  const cacheKey = c.kind === 'fs' ? `fs:${c.dir}` : `cloud:${c.url}`;
  const cache = (g.__studioBackends ??= new Map());
  let b = cache.get(cacheKey);
  if (!b) {
    b =
      c.kind === 'fs'
        ? { kind: 'fs', store: new FsStore(c.dir), files: new FsFiles(c.dir) }
        : { kind: 'cloud', store: new RedisStore(createRedisClient(c.url, c.token)), files: new BlobFiles() };
    cache.set(cacheKey, b);
  }
  return b;
}

export function getBackend(): Backend {
  const b = tryBackend();
  if (!b) throw new HttpError(503, 'Storage is not configured.');
  return b;
}
