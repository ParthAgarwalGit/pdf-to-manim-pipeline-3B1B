// Dev-only stand-in for Vercel Blob, active only with the fs driver (404 otherwise). Serves
// jobs/<id>/(input.pdf|video.mp4|poster.jpg) through HMAC-signed URLs: PUT streams to disk under
// the signed size cap; GET/HEAD support single byte ranges for video seeking.

import { createReadStream } from 'node:fs';
import { Readable } from 'node:stream';
import { tryBackend } from '@/lib/backend';
import { FsFiles } from '@/lib/files/fs';
import { parseBlobPath } from '@/lib/files/types';
import { handle, HttpError, json } from '@/lib/http';
import { parseRange } from '@/lib/range';

type Ctx = { params: Promise<{ path: string[] }> };

async function devFiles(ctx: Ctx): Promise<{ files: FsFiles; pathname: string }> {
  // Never served by a production build, whatever STORE says.
  if (process.env.NODE_ENV === 'production') throw new HttpError(404, 'Not found.');
  const b = tryBackend();
  if (!b || b.kind !== 'fs' || !(b.files instanceof FsFiles)) throw new HttpError(404, 'Not found.');
  const pathname = ((await ctx.params).path ?? []).join('/');
  if (!parseBlobPath(pathname)) throw new HttpError(404, 'Not found.');
  return { files: b.files, pathname };
}

export async function PUT(req: Request, ctx: Ctx) {
  return handle(async () => {
    const { files, pathname } = await devFiles(ctx);
    const { contentType, maxBytes, allowOverwrite } = await files.verify('PUT', pathname, new URL(req.url).searchParams);
    const sent = (req.headers.get('content-type') ?? '').split(';')[0].trim().toLowerCase();
    if (sent !== contentType) throw new HttpError(415, `The upload must be sent as ${contentType}.`);
    const declared = req.headers.get('content-length');
    if (declared !== null && Number(declared) > maxBytes) {
      throw new HttpError(413, 'The file is larger than this upload allows.');
    }
    if (!req.body) throw new HttpError(400, 'The upload is empty.');
    const size = await files.writeStream(pathname, req.body, maxBytes, allowOverwrite);
    return json({ pathname, size });
  });
}

function fileStream(file: string, start: number, end: number): ReadableStream<Uint8Array> {
  return Readable.toWeb(createReadStream(file, { start, end })) as unknown as ReadableStream<Uint8Array>;
}

async function serve(req: Request, ctx: Ctx, withBody: boolean): Promise<Response> {
  return handle(async () => {
    const { files, pathname } = await devFiles(ctx);
    const { contentType } = await files.verify('GET', pathname, new URL(req.url).searchParams);
    const file = files.filePath(pathname);
    const meta = await files.head(pathname);
    if (!meta) throw new HttpError(404, 'Not found.');
    const size = meta.size;
    const headers: Record<string, string> = {
      'content-type': contentType,
      'accept-ranges': 'bytes',
      'cache-control': 'private, max-age=3600',
    };
    const rangeHeader = req.headers.get('range');
    const range = rangeHeader ? parseRange(rangeHeader, size) : null;
    if (range === 'unsatisfiable') {
      return new Response(null, { status: 416, headers: { ...headers, 'content-range': `bytes */${size}` } });
    }
    if (range) {
      const length = range.end - range.start + 1;
      return new Response(withBody ? fileStream(file, range.start, range.end) : null, {
        status: 206,
        headers: { ...headers, 'content-range': `bytes ${range.start}-${range.end}/${size}`, 'content-length': String(length) },
      });
    }
    const body = withBody && size > 0 ? fileStream(file, 0, size - 1) : null;
    return new Response(body, { status: 200, headers: { ...headers, 'content-length': String(size) } });
  });
}

export async function GET(req: Request, ctx: Ctx) {
  return serve(req, ctx, true);
}

export async function HEAD(req: Request, ctx: Ctx) {
  return serve(req, ctx, false);
}
