// fs driver: files under <DATA_DIR>/files, served by the dev-only route /api/dev-files/[...path]
// through HMAC-signed absolute URLs. The signature covers method, path, expiry, content type,
// size cap and whether a PUT may replace an existing file, so a URL grants exactly one kind of
// access to one file until it expires.

import { createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { createWriteStream, promises as fsp } from 'node:fs';
import path from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { HttpError } from '../http';
import { CONTENT_TYPES, type Files, parseBlobPath, type PresignedPut, type PutConstraints } from './types';

const g = globalThis as typeof globalThis & { __studioDevFileKeys?: Map<string, Buffer> };

export type SignedMethod = 'GET' | 'PUT';

export class FsFiles implements Files {
  readonly kind = 'fs' as const;
  readonly root: string;

  constructor(readonly dir: string) {
    this.root = path.join(dir, 'files');
  }

  /** A random signing key persisted next to the data, so URLs survive a dev-server restart. */
  private async key(): Promise<Buffer> {
    const keys = (g.__studioDevFileKeys ??= new Map());
    const cached = keys.get(this.dir);
    if (cached) return cached;
    const file = path.join(this.dir, 'dev-files.key');
    let hex: string;
    try {
      hex = (await fsp.readFile(file, 'utf8')).trim();
    } catch {
      hex = randomBytes(32).toString('hex');
      await fsp.mkdir(this.dir, { recursive: true });
      await fsp.writeFile(file, hex, { encoding: 'utf8', flag: 'wx' }).catch(async () => {
        hex = (await fsp.readFile(file, 'utf8')).trim(); // another request created it first
      });
    }
    const key = Buffer.from(hex, 'hex');
    keys.set(this.dir, key);
    return key;
  }

  private async sign(method: SignedMethod, pathname: string, exp: number, ct: string, max: string, ow: string) {
    const payload = [method, pathname, String(exp), ct, max, ow].join('\n');
    return createHmac('sha256', await this.key()).update(payload).digest('base64url');
  }

  async presignPut(pathname: string, c: PutConstraints, base: string): Promise<PresignedPut> {
    const exp = Date.now() + c.validForMs;
    const max = String(Math.floor(c.maxBytes));
    const ow = c.allowOverwrite ? '1' : '0';
    const sig = await this.sign('PUT', pathname, exp, c.contentType, max, ow);
    const q = new URLSearchParams({ m: 'PUT', e: String(exp), ct: c.contentType, max, ow, sig });
    return { url: `${base}/api/dev-files/${pathname}?${q}`, method: 'PUT', headers: { 'content-type': c.contentType } };
  }

  async presignGet(pathname: string, validForMs: number, base: string): Promise<string> {
    const exp = Date.now() + validForMs;
    const sig = await this.sign('GET', pathname, exp, '', '', '');
    const q = new URLSearchParams({ m: 'GET', e: String(exp), sig });
    return `${base}/api/dev-files/${pathname}?${q}`;
  }

  /**
   * Check a signed URL. Throws 403 for a bad/expired signature. Returns the signed constraints.
   * Only allowed pathnames ever reach here (the route checks parseBlobPath first).
   */
  async verify(
    method: SignedMethod,
    pathname: string,
    q: URLSearchParams,
  ): Promise<{ contentType: string; maxBytes: number; allowOverwrite: boolean }> {
    const denied = new HttpError(403, 'This link is invalid or has expired.');
    if (q.get('m') !== method) throw denied;
    const exp = Number(q.get('e'));
    if (!Number.isFinite(exp) || exp < Date.now()) throw denied;
    const ct = method === 'PUT' ? (q.get('ct') ?? '') : '';
    const max = method === 'PUT' ? (q.get('max') ?? '') : '';
    const ow = method === 'PUT' ? (q.get('ow') ?? '') : '';
    const expected = Buffer.from(await this.sign(method, pathname, exp, ct, max, ow));
    const given = Buffer.from(q.get('sig') ?? '');
    if (given.length !== expected.length || !timingSafeEqual(given, expected)) throw denied;
    const parsed = parseBlobPath(pathname);
    if (!parsed) throw denied;
    return {
      contentType: method === 'PUT' ? ct : CONTENT_TYPES[parsed.name],
      maxBytes: method === 'PUT' ? Number(max) : Infinity,
      allowOverwrite: ow === '1',
    };
  }

  filePath(pathname: string): string {
    if (!parseBlobPath(pathname)) throw new Error(`Refusing a non-blob path: ${pathname}`);
    return path.join(this.root, ...pathname.split('/'));
  }

  async head(pathname: string): Promise<{ size: number } | null> {
    try {
      const st = await fsp.stat(this.filePath(pathname));
      return st.isFile() ? { size: st.size } : null;
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') return null;
      throw err;
    }
  }

  async del(pathnames: string[]): Promise<void> {
    await Promise.all(pathnames.map((p) => fsp.rm(this.filePath(p), { force: true })));
  }

  /**
   * Stream a request body to disk, failing with 413 once it passes `maxBytes`. Without
   * `allowOverwrite` an existing file is never replaced (409), like Blob's allowOverwrite:false.
   */
  async writeStream(
    pathname: string,
    body: ReadableStream<Uint8Array>,
    maxBytes: number,
    allowOverwrite: boolean,
  ): Promise<number> {
    const dest = this.filePath(pathname);
    const exists = () => new HttpError(409, 'This file has already been uploaded.');
    if (!allowOverwrite && (await this.head(pathname))) throw exists();
    await fsp.mkdir(path.dirname(dest), { recursive: true });
    const tmp = `${dest}.${randomBytes(6).toString('hex')}.part`;
    let written = 0;
    const cap = new Transform({
      transform(chunk: Buffer, _enc, cb) {
        written += chunk.length;
        if (written > maxBytes) cb(new HttpError(413, 'The file is larger than this upload allows.'));
        else cb(null, chunk);
      },
    });
    try {
      await pipeline(Readable.fromWeb(body as import('node:stream/web').ReadableStream), cap, createWriteStream(tmp));
      if (allowOverwrite) {
        await fsp.rename(tmp, dest);
      } else {
        // link() fails if dest exists, so a concurrent PUT cannot slip in between check and write.
        await fsp.link(tmp, dest).catch((err: NodeJS.ErrnoException) => {
          throw err.code === 'EEXIST' ? exists() : err;
        });
        await fsp.rm(tmp, { force: true });
      }
    } catch (err) {
      await fsp.rm(tmp, { force: true });
      throw err;
    }
    return written;
  }
}
