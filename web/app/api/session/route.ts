import {
  accessCodeSha256Hex,
  checkAccessCode,
  clearedSessionCookieHeader,
  createSessionToken,
  sessionCookieHeader,
  takeCodeAttempt,
} from '@/lib/auth';
import { getBackend } from '@/lib/backend';
import { handle, HttpError, json, readJsonObject } from '@/lib/http';

/** Exchange the access code for the `studio` session cookie. */
export async function POST(req: Request) {
  return handle(async () => {
    if (!accessCodeSha256Hex()) throw new HttpError(503, 'Access is not configured.');
    const { store } = getBackend();
    // Count the attempt first, check the code only after: parallel guesses cannot all slip in
    // before the counter moves.
    if (!(await takeCodeAttempt(store, req))) {
      throw new HttpError(429, 'Too many wrong codes. Please wait 15 minutes and try again.');
    }
    const body = await readJsonObject(req);
    const code = typeof body.code === 'string' ? body.code.slice(0, 200) : '';
    if (!checkAccessCode(code)) throw new HttpError(401, 'That access code is not right.');
    return json({ ok: true }, 200, { 'set-cookie': sessionCookieHeader(createSessionToken()) });
  });
}

/** Sign out: clear the cookie. */
export async function DELETE() {
  return json({ ok: true }, 200, { 'set-cookie': clearedSessionCookieHeader() });
}
