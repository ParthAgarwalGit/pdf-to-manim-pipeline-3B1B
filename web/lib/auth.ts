// Access code, the `studio` session cookie, the worker bearer token and the code-attempt rate
// limit. Everything fails closed: with no access env (dev included) protected routes answer 503.

import { createHash, createHmac, timingSafeEqual } from 'node:crypto';
import { cookies } from 'next/headers';
import { redirect } from 'next/navigation';
import { type Backend, getBackend } from './backend';
import { clientIp, HttpError } from './http';
import type { Store } from './store/types';
import { DAY_MS } from './time';

export const SESSION_COOKIE = 'studio';
export const SESSION_DAYS = 30;
export const MAX_FAILED_CODES = 8;
export const FAILED_CODE_WINDOW_S = 15 * 60;

export interface Session {
  expiresAt: number;
}

const HEX64 = /^[0-9a-f]{64}$/;

function sha256(text: string): Buffer {
  return createHash('sha256').update(text, 'utf8').digest();
}

/** sha256 of the access code (lowercase hex) from ACCESS_CODE_SHA256 or ACCESS_CODE; null when unset. */
export function accessCodeSha256Hex(): string | null {
  const hex = process.env.ACCESS_CODE_SHA256?.trim().toLowerCase();
  if (hex) return HEX64.test(hex) ? hex : null;
  const plain = process.env.ACCESS_CODE?.trim();
  return plain ? sha256(plain).toString('hex') : null;
}

function requireAccessHash(): string {
  const hex = accessCodeSha256Hex();
  if (!hex) throw new HttpError(503, 'Access is not configured.');
  return hex;
}

/** Trimmed input, compared by sha256, timing-safe. */
export function checkAccessCode(input: string): boolean {
  const hex = requireAccessHash();
  return timingSafeEqual(sha256(input.trim()), Buffer.from(hex, 'hex'));
}

function sessionKey(accessHex: string): Buffer {
  return sha256(`studio-session:${accessHex}`);
}

function sessionSig(accessHex: string, expiresAt: number): string {
  return createHmac('sha256', sessionKey(accessHex)).update(`v1.${expiresAt}`).digest('base64url');
}

/** `v1.<expiryMs>.<base64url HMAC-SHA256>`; changing the access code invalidates every session. */
export function createSessionToken(now: number = Date.now()): string {
  const hex = requireAccessHash();
  const expiresAt = now + SESSION_DAYS * DAY_MS;
  return `v1.${expiresAt}.${sessionSig(hex, expiresAt)}`;
}

export function verifySessionToken(token: string | undefined | null, now: number = Date.now()): Session | null {
  const hex = accessCodeSha256Hex();
  if (!hex || !token) return null;
  const parts = token.split('.');
  if (parts.length !== 3 || parts[0] !== 'v1' || !/^\d{1,16}$/.test(parts[1])) return null;
  const expiresAt = Number(parts[1]);
  if (expiresAt <= now) return null;
  const want = Buffer.from(sessionSig(hex, expiresAt));
  const got = Buffer.from(parts[2]);
  if (got.length !== want.length || !timingSafeEqual(got, want)) return null;
  return { expiresAt };
}

function cookieAttrs(maxAgeSeconds: number): string {
  const secure = process.env.NODE_ENV === 'production' ? '; Secure' : '';
  return `Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAgeSeconds}${secure}`;
}

export function sessionCookieHeader(token: string): string {
  return `${SESSION_COOKIE}=${token}; ${cookieAttrs(SESSION_DAYS * 24 * 60 * 60)}`;
}

export function clearedSessionCookieHeader(): string {
  return `${SESSION_COOKIE}=; ${cookieAttrs(0)}`;
}

function readCookie(header: string | null, name: string): string | undefined {
  if (!header) return undefined;
  for (const part of header.split(';')) {
    const eq = part.indexOf('=');
    if (eq < 0) continue;
    if (part.slice(0, eq).trim() === name) return part.slice(eq + 1).trim();
  }
  return undefined;
}

/** Route handlers: the session from the request's cookie header, or null. */
export function getSessionFromRequest(req: Request): Session | null {
  return verifySessionToken(readCookie(req.headers.get('cookie'), SESSION_COOKIE));
}

/** Server components: the session from next/headers cookies, or null. */
export async function getSession(): Promise<Session | null> {
  const jar = await cookies();
  return verifySessionToken(jar.get(SESSION_COOKIE)?.value);
}

/** Only same-site absolute paths, so `next` cannot become an open redirect. */
export function safeNextPath(nextPath: string): string {
  return nextPath.startsWith('/') && !nextPath.startsWith('//') && !nextPath.startsWith('/\\') ? nextPath : '/';
}

/** Server components: the session, or a redirect to `/access?next=...`. */
export async function requireSession(nextPath: string): Promise<Session> {
  const session = await getSession();
  if (!session) redirect(`/access?next=${encodeURIComponent(safeNextPath(nextPath))}`);
  return session;
}

/** User routes: 503 when access or storage is unconfigured, 401 without a valid session. */
export function requireUser(req: Request): Backend {
  requireAccessHash();
  if (!getSessionFromRequest(req)) throw new HttpError(401, 'Sign in with the access code first.');
  return getBackend();
}

/** Worker routes: `Authorization: Bearer <token>`, sha256 compared to WORKER_TOKEN_SHA256. */
export function requireWorker(req: Request): Backend {
  const want = process.env.WORKER_TOKEN_SHA256?.trim().toLowerCase();
  if (!want || !HEX64.test(want)) throw new HttpError(503, 'The worker token is not configured.');
  const m = /^Bearer\s+(\S+)\s*$/i.exec(req.headers.get('authorization') ?? '');
  if (!m || !timingSafeEqual(sha256(m[1]), Buffer.from(want, 'hex'))) {
    throw new HttpError(401, 'The worker token is missing or wrong.');
  }
  return getBackend();
}

function rateKey(req: Request): string {
  return `rl:code:${createHash('sha256').update(clientIp(req)).digest('hex').slice(0, 32)}`;
}

/**
 * Take one code attempt for this IP; false once the window's MAX_FAILED_CODES are used up. The
 * counter is incremented (atomically) before any code is checked, so concurrent attempts each
 * get their own count and at most MAX_FAILED_CODES of them are ever checked. A correct code
 * uses up an attempt too; nothing is given back.
 */
export async function takeCodeAttempt(store: Store, req: Request): Promise<boolean> {
  return (await store.incrCounter(rateKey(req), FAILED_CODE_WINDOW_S)) <= MAX_FAILED_CODES;
}
