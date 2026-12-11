// Small HTTP helpers shared by every route handler: the `{error}` shape, a capped JSON body
// reader, and a wrapper that turns thrown HttpErrors into responses.

export const MAX_JSON_BYTES = 16 * 1024;

export class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'HttpError';
  }
}

const NO_STORE = { 'cache-control': 'no-store' };

export function json(body: unknown, status = 200, headers?: HeadersInit): Response {
  const h = new Headers(headers);
  for (const [k, v] of Object.entries(NO_STORE)) if (!h.has(k)) h.set(k, v);
  return Response.json(body, { status, headers: h });
}

export function errorResponse(status: number, message: string): Response {
  return json({ error: message }, status);
}

/** Run a handler body; HttpErrors become `{error}` responses, anything else a logged 500. */
export async function handle(fn: () => Promise<Response>): Promise<Response> {
  try {
    return await fn();
  } catch (err) {
    if (err instanceof HttpError) return errorResponse(err.status, err.message);
    console.error('[studio] unhandled error', err);
    return errorResponse(500, 'Something went wrong. Please try again.');
  }
}

/**
 * Read a JSON body of at most `maxBytes` (default 16 KB). Over the cap → 413; not JSON → 400.
 * Reads the stream incrementally so an oversized body is never buffered whole.
 */
export async function readJson(req: Request, maxBytes: number = MAX_JSON_BYTES): Promise<unknown> {
  const declared = req.headers.get('content-length');
  if (declared !== null && Number(declared) > maxBytes) {
    throw new HttpError(413, 'The request body is too large.');
  }
  const chunks: Uint8Array[] = [];
  let total = 0;
  if (req.body) {
    const reader = req.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > maxBytes) {
        await reader.cancel().catch(() => {});
        throw new HttpError(413, 'The request body is too large.');
      }
      chunks.push(value);
    }
  }
  const buf = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    buf.set(c, offset);
    offset += c.byteLength;
  }
  const text = new TextDecoder().decode(buf);
  try {
    return JSON.parse(text);
  } catch {
    throw new HttpError(400, 'The request body must be JSON.');
  }
}

/** Read a JSON body that must be an object. */
export async function readJsonObject(req: Request): Promise<Record<string, unknown>> {
  const body = await readJson(req);
  if (!isObject(body)) throw new HttpError(400, 'The request body must be a JSON object.');
  return body;
}

export function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

/** First x-forwarded-for entry, else 'local'. */
export function clientIp(req: Request): string {
  const xff = req.headers.get('x-forwarded-for');
  const first = xff?.split(',')[0]?.trim();
  return first ? first : 'local';
}

/** The public base URL for absolute links: env PUBLIC_URL, else the request's origin. */
export function baseUrl(req: Request): string {
  const env = process.env.PUBLIC_URL?.trim();
  if (env) return env.replace(/\/+$/, '');
  return new URL(req.url).origin;
}
