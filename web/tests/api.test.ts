// Route handlers end to end on the fs drivers (temp data dir per test).

import { writeFileSync } from 'node:fs';
import path from 'node:path';
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { getBackend } from '@/lib/backend';
import type { Job } from '@/lib/types';
import {
  body,
  BRIEF,
  DEEP,
  devFetch,
  freshEnv,
  JPG_BYTES,
  login,
  MP4_BYTES,
  PDF_BYTES,
  removeTempDirs,
  session,
  userApi,
  workerApi,
  workerReport,
} from './helpers';

beforeEach(() => {
  freshEnv();
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});
afterAll(() => removeTempDirs());

type User = ReturnType<typeof userApi>;
type Worker = ReturnType<typeof workerApi>;

/** create → PUT the PDF through dev-files → submit. */
async function queuedJob(user: User, options = BRIEF, fileName = 'Rocket Science.pdf'): Promise<Job> {
  const created = await user.create({ fileName, bytes: PDF_BYTES.length, options });
  expect(created.status).toBe(201);
  const { job, upload } = await body(created);
  const put = await devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES });
  expect(put.status).toBe(200);
  const submitted = await user.submit(job.id);
  expect(submitted.status).toBe(200);
  return (await body(submitted)).job;
}

/** claim → upload video (+ poster) → complete. */
async function finishJob(worker: Worker, jobId: string, withPoster = true): Promise<Job> {
  const v = await body(await worker.upload(jobId, { kind: 'video', bytes: MP4_BYTES.length }));
  expect((await devFetch(v.url, { method: 'PUT', headers: v.headers, body: MP4_BYTES })).status).toBe(200);
  if (withPoster) {
    const p = await body(await worker.upload(jobId, { kind: 'poster', bytes: JPG_BYTES.length }));
    expect((await devFetch(p.url, { method: 'PUT', headers: p.headers, body: JPG_BYTES })).status).toBe(200);
  }
  const done = await worker.complete(jobId, {
    costUsd: 2.5,
    video: { bytes: MP4_BYTES.length, seconds: 12.5, width: 1280, height: 720 },
    poster: withPoster,
    report: { runStatus: 'SUCCESS', scenesTotal: 5, scenesOk: 5, message: null },
  });
  expect(done.status).toBe(200);
  return (await body(done)).job;
}

describe('1. full happy path', () => {
  it('session → create → upload → submit → claim → progress → video → complete → media', async () => {
    const { res: loginRes, cookie } = await login();
    expect(loginRes.status).toBe(200);
    expect(await body(loginRes)).toEqual({ ok: true });
    const setCookie = loginRes.headers.get('set-cookie')!;
    expect(setCookie).toMatch(/^studio=v1\.\d+\.[A-Za-z0-9_-]+; /);
    expect(setCookie).toContain('HttpOnly');
    expect(setCookie).toContain('SameSite=Lax');
    expect(setCookie).toContain('Path=/');
    expect(setCookie).toContain(`Max-Age=${30 * 24 * 3600}`);

    const user = userApi(cookie!);
    const worker = workerApi();

    // create
    const created = await user.create({ fileName: 'C:\\fakepath\\Rocket Science.pdf', bytes: PDF_BYTES.length, options: BRIEF });
    expect(created.status).toBe(201);
    const { job: newJob, upload } = await body(created);
    expect(newJob.id).toMatch(/^j[a-z2-7]{20}$/);
    expect(newJob.title).toBe('Rocket Science');
    expect(newJob.status).toBe('uploading');
    expect(newJob.budgetUsd).toBe(4);
    expect(upload.method).toBe('PUT');
    expect(upload.headers).toEqual({ 'content-type': 'application/pdf' });
    expect(upload.url.startsWith(`http://localhost:3000/api/dev-files/jobs/${newJob.id}/input.pdf?`)).toBe(true);

    // a wrong content type is refused, the right one is stored
    expect((await devFetch(upload.url, { method: 'PUT', headers: { 'content-type': 'text/plain' }, body: PDF_BYTES })).status).toBe(415);
    expect((await devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES })).status).toBe(200);

    // submit
    const submitted = await body(await user.submit(newJob.id));
    expect(submitted.job.status).toBe('queued');
    expect(submitted.job.pdfBytes).toBe(PDF_BYTES.length);
    const view = await body(await user.get(newJob.id));
    expect(view.queuePosition).toBe(1);
    expect(view.media).toBeNull();

    // claim: gets the pdfUrl, and the PDF bytes come back from it
    const claimRes = await worker.claim(30);
    expect(claimRes.status).toBe(200);
    const claim = await body(claimRes);
    expect(claim.job.id).toBe(newJob.id);
    expect(claim.job.status).toBe('running');
    expect(claim.job.phase).toBe('starting');
    expect(claim.job.attempts).toBe(1);
    expect(claim.job.startedAt).not.toBeNull();
    const pdfRes = await devFetch(claim.pdfUrl);
    expect(pdfRes.status).toBe(200);
    expect(pdfRes.headers.get('content-type')).toBe('application/pdf');
    expect(new Uint8Array(await pdfRes.arrayBuffer())).toEqual(PDF_BYTES);

    // progress (with a busy heartbeat)
    const prog = await worker.progress(newJob.id, {
      phase: 'rendering',
      message: 'Rendering scene 2 of 5',
      scenesDone: 1,
      scenesTotal: 5,
      costUsd: 1.25,
      worker: workerReport({ state: 'busy', jobId: newJob.id, committedTodayUsd: 4 }),
    });
    expect(prog.status).toBe(200);
    expect(await body(prog)).toEqual({ cancelRequested: false });
    const running = await body(await user.get(newJob.id));
    expect(running.job).toMatchObject({ phase: 'rendering', scenesDone: 1, scenesTotal: 5, costUsd: 1.25, message: 'Rendering scene 2 of 5' });

    // restart-recovery views
    const runningList = await body(await worker.running());
    expect(runningList.jobs.map((j: Job) => j.id)).toEqual([newJob.id]);
    const wj = await body(await worker.job(newJob.id));
    expect(wj.pdfUrl).toContain('/api/dev-files/');
    expect(await body(await worker.releaseInput(newJob.id))).toEqual({ ok: true });
    expect((await body(await worker.job(newJob.id))).pdfUrl).toBeNull();

    // video + poster upload URLs, then complete
    const videoUrl = await body(await worker.upload(newJob.id, { kind: 'video', bytes: MP4_BYTES.length }));
    expect(videoUrl.method).toBe('PUT');
    expect(videoUrl.headers).toEqual({ 'content-type': 'video/mp4' });
    const done = await finishJob(worker, newJob.id);
    expect(done.status).toBe('done');
    expect(done.phase).toBe('done');
    expect(done.costUsd).toBe(2.5);
    expect(done.video).toEqual({ bytes: MP4_BYTES.length, seconds: 12.5, width: 1280, height: 720, poster: true });
    expect(Date.parse(done.expiresAt!) - Date.parse(done.finishedAt!)).toBe(14 * 24 * 3600 * 1000);
    expect((await body(await worker.running())).jobs).toEqual([]);

    // media URLs; a ranged GET of the video gives 206 and the right bytes
    const final = await body(await user.get(newJob.id));
    expect(final.queuePosition).toBeNull();
    expect(final.media.videoUrl).toContain(`/api/dev-files/jobs/${newJob.id}/video.mp4?`);
    expect(final.media.posterUrl).toContain(`/api/dev-files/jobs/${newJob.id}/poster.jpg?`);
    const ranged = await devFetch(final.media.videoUrl, { headers: { range: 'bytes=2-5' } });
    expect(ranged.status).toBe(206);
    expect(ranged.headers.get('content-range')).toBe(`bytes 2-5/${MP4_BYTES.length}`);
    expect(ranged.headers.get('accept-ranges')).toBe('bytes');
    expect(ranged.headers.get('content-type')).toBe('video/mp4');
    expect(ranged.headers.get('content-length')).toBe('4');
    expect(new Uint8Array(await ranged.arrayBuffer())).toEqual(MP4_BYTES.slice(2, 6));
    const whole = await devFetch(final.media.videoUrl);
    expect(whole.status).toBe(200);
    expect(new Uint8Array(await whole.arrayBuffer())).toEqual(MP4_BYTES);
    expect((await devFetch(final.media.videoUrl, { headers: { range: 'bytes=999-' } })).status).toBe(416);
    // a URL signed for GET cannot be used to PUT
    expect((await devFetch(final.media.videoUrl, { method: 'PUT', headers: { 'content-type': 'video/mp4' }, body: MP4_BYTES })).status).toBe(403);

    // list by ids (unknown and malformed ids skipped)
    const list = await body(await user.list(`${newJob.id},jaaaaaaaaaaaaaaaaaaaa,not-an-id`));
    expect(list.jobs.map((j: Job) => j.id)).toEqual([newJob.id]);

    // status mirrors the heartbeat
    const status = await body(await user.status());
    expect(status.worker).toMatchObject({ online: true, state: 'busy', jobId: newJob.id });
    expect(typeof status.worker.lastSeen).toBe('string');
    expect(status.budget).toMatchObject({ capUsd: 60, spentTodayUsd: 0, committedTodayUsd: 4 });
    expect(status.queue).toEqual({ length: 0 });
    expect(status.limits).toEqual({ maxPdfMb: 40, briefBudgetUsd: 4, deepBudgetUsd: 30, retentionDays: 14 });
  });

  it('signs a done job\'s media URLs once and reuses them for 5 h', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-05-02T10:00:00Z'));
    const user = userApi(await session());
    const worker = workerApi();
    const job = await queuedJob(user);
    await worker.claim(30);
    await finishJob(worker, job.id, false);

    const sign = vi.spyOn(getBackend().files, 'presignGet');
    const first = await body(await user.get(job.id));
    const second = await body(await user.get(job.id));
    expect(sign).toHaveBeenCalledTimes(1);
    expect(first.media).toEqual({ videoUrl: expect.stringContaining('/video.mp4?'), posterUrl: null });
    expect(second.media).toEqual(first.media);

    vi.setSystemTime(new Date('2026-05-02T15:00:01Z')); // the cached URLs would have < 1 h left
    const third = await body(await user.get(job.id));
    expect(sign).toHaveBeenCalledTimes(2);
    expect(third.media.videoUrl).not.toBe(first.media.videoUrl);
  });

  it('reports the worker offline after 150 s without a heartbeat', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-05-01T10:00:00Z'));
    const user = userApi(await session());
    await workerApi().heartbeat(workerReport({ state: 'idle' }));
    expect((await body(await user.status())).worker).toMatchObject({ online: true, state: 'idle' });
    vi.setSystemTime(new Date('2026-05-01T10:02:31Z'));
    expect((await body(await user.status())).worker).toMatchObject({ online: false, state: 'offline', jobId: null });
  });
});

describe('2. claim budget filter', () => {
  it('skips an older $30 deep job for a newer $4 brief job when only $10 fits', async () => {
    const user = userApi(await session());
    const worker = workerApi();
    const deep = await queuedJob(user, DEEP, 'deep.pdf');
    await new Promise((r) => setTimeout(r, 5));
    const brief = await queuedJob(user, BRIEF, 'brief.pdf');
    expect(deep.budgetUsd).toBe(30);
    expect(brief.budgetUsd).toBe(4);

    expect(await body(await worker.claim(3))).toEqual({ job: null, pdfUrl: null });
    const claimed = await body(await worker.claim(10));
    expect(claimed.job.id).toBe(brief.id);
    expect(await body(await worker.claim(3))).toEqual({ job: null, pdfUrl: null });
    // the deep job is still queued, first in line, and is taken when the budget allows
    expect((await body(await user.get(deep.id))).queuePosition).toBe(1);
    expect((await body(await worker.claim(30))).job.id).toBe(deep.id);
  });

  it('lets only one of two concurrent claimers win a job', async () => {
    const user = userApi(await session());
    const job = await queuedJob(user);
    const [a, b] = await Promise.all([workerApi().claim(30), workerApi().claim(30)]);
    const winners = [await body(a), await body(b)].filter((r) => r.job !== null);
    expect(winners).toHaveLength(1);
    expect(winners[0].job.id).toBe(job.id);
    expect(winners[0].job.attempts).toBe(1);
  });
});

describe('3. cancel', () => {
  it('cancels a queued job and removes it from the queue', async () => {
    const user = userApi(await session());
    const job = await queuedJob(user);
    expect((await body(await user.status())).queue.length).toBe(1);
    const res = await user.cancel(job.id);
    expect(res.status).toBe(200);
    const { job: cancelled } = await body(res);
    expect(cancelled.status).toBe('cancelled');
    expect((await body(await user.status())).queue.length).toBe(0);
    expect(await body(await workerApi().claim(30))).toEqual({ job: null, pdfUrl: null });
    expect(await getBackend().files.head(`jobs/${job.id}/input.pdf`)).toBeNull();
  });

  it('cancels an uploading job', async () => {
    const user = userApi(await session());
    const { job } = await body(await user.create({ fileName: 'a.pdf', bytes: 10, options: BRIEF }));
    const { job: cancelled } = await body(await user.cancel(job.id));
    expect(cancelled.status).toBe('cancelled');
    expect((await user.submit(job.id)).status).toBe(409);
  });

  it('flags a running job; progress reports it; fail → cancelled', async () => {
    const user = userApi(await session());
    const worker = workerApi();
    const job = await queuedJob(user);
    expect((await body(await worker.claim(30))).job.id).toBe(job.id);

    const { job: flagged } = await body(await user.cancel(job.id));
    expect(flagged.status).toBe('running');
    expect(flagged.cancelRequested).toBe(true);

    expect(await body(await worker.progress(job.id, { phase: 'animating', message: 'still going' }))).toEqual({ cancelRequested: true });
    const failed = await body(await worker.fail(job.id, { costUsd: 0.5, error: 'Cancelled' }));
    expect(failed.job.status).toBe('cancelled');
    expect(failed.job.costUsd).toBe(0.5);
    expect((await body(await worker.running())).jobs).toEqual([]);
  });

  it('fail without a cancel request → failed with the error', async () => {
    const user = userApi(await session());
    const worker = workerApi();
    const job = await queuedJob(user);
    await worker.claim(30);
    const failed = await body(await worker.fail(job.id, { costUsd: 1, error: 'Error: LaTeX\u0000 failed\n on scene 3' }));
    expect(failed.job.status).toBe('failed');
    expect(failed.job.error).toBe('Error: LaTeX failed on scene 3');
    expect((await worker.progress(job.id, { phase: 'rendering' })).status).toBe(409);
  });
});

describe('4. auth and validation', () => {
  it('wrong code → 401; the 9th failure from one IP → 429', async () => {
    for (let i = 0; i < 8; i++) {
      const { res } = await login('wrong code', '203.0.113.7');
      expect(res.status).toBe(401);
      expect(await body(res)).toEqual({ error: expect.any(String) });
    }
    expect((await login('wrong code', '203.0.113.7')).res.status).toBe(429);
    expect((await login(ACCESS(), '203.0.113.7, 10.0.0.1')).res.status).toBe(429);
    // another IP is unaffected; the code is trimmed
    expect((await login(`  ${ACCESS()}  `, '198.51.100.2')).res.status).toBe(200);
  });

  it('20 concurrent wrong codes: at most 8 are checked, the rest get 429', async () => {
    const results = await Promise.all(Array.from({ length: 20 }, () => login('wrong code', '203.0.113.9')));
    const statuses = results.map((r) => r.res.status);
    expect(statuses.filter((s) => s === 401)).toHaveLength(8);
    expect(statuses.filter((s) => s === 429)).toHaveLength(12);
  });

  it('protected routes need a valid session', async () => {
    expect((await userApi(undefined).status()).status).toBe(401);
    expect((await userApi('v1.99999999999999.forged').status()).status).toBe(401);
    expect((await userApi(await session()).status()).status).toBe(200);
  });

  it('fails closed without access configuration (503)', async () => {
    const cookie = await session();
    freshEnv({ ACCESS_CODE: undefined });
    const res = await userApi(cookie).status();
    expect(res.status).toBe(503);
    expect(await body(res)).toEqual({ error: 'Access is not configured.' });
    expect((await login()).res.status).toBe(503);
  });

  it('accepts ACCESS_CODE_SHA256 instead of the plain code', async () => {
    freshEnv({ ACCESS_CODE: undefined, ACCESS_CODE_SHA256: '9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08' }); // "test"
    expect((await login('test')).res.status).toBe(200);
    expect((await login('nope')).res.status).toBe(401);
  });

  it('missing or wrong worker token → 401', async () => {
    const missing = await workerApi(null).claim(30);
    expect(missing.status).toBe(401);
    expect(await body(missing)).toEqual({ error: expect.any(String) });
    expect((await workerApi('not-the-token').claim(30)).status).toBe(401);
    expect((await workerApi('not-the-token').running()).status).toBe(401);
    expect((await workerApi().claim(30)).status).toBe(200);
  });

  it('invalid job id → 404', async () => {
    const user = userApi(await session());
    for (const bad of ['nope', 'J' + 'a'.repeat(20), 'j' + 'a'.repeat(19), 'j' + '1'.repeat(20), '../../etc']) {
      expect((await user.get(bad)).status).toBe(404);
      expect((await user.cancel(bad)).status).toBe(404);
      expect((await workerApi().progress(bad, { phase: 'reading' })).status).toBe(404);
    }
    expect((await user.get('j' + 'a'.repeat(20))).status).toBe(404); // well-formed but unknown
  });

  it('options outside the allowlist → 400', async () => {
    const user = userApi(await session());
    const tries: unknown[] = [
      { ...BRIEF, targetMinutes: 15 },
      { ...DEEP, targetMinutes: 5 },
      { ...BRIEF, mode: 'epic' },
      { ...BRIEF, voice: 'robot' },
      { ...BRIEF, audience: 'phd' },
      { ...BRIEF, presenter: 'yes' },
      { ...BRIEF, extra: '--rm -rf' },
      { mode: 'brief' },
      null,
    ];
    for (const options of tries) {
      const res = await user.create({ fileName: 'a.pdf', bytes: 100, options });
      expect(res.status).toBe(400);
      expect(await body(res)).toEqual({ error: expect.any(String) });
    }
    expect((await user.create({ fileName: '', bytes: 100, options: BRIEF })).status).toBe(400);
    expect((await user.create({ fileName: 'a.pdf', bytes: -1, options: BRIEF })).status).toBe(400);
    expect((await user.create({ fileName: 'a.pdf', bytes: 100, options: { ...BRIEF, targetMinutes: null } })).status).toBe(201);
  });

  it('too big → 413 (PDF size and JSON body)', async () => {
    const user = userApi(await session());
    expect((await user.create({ fileName: 'a.pdf', bytes: 40 * 1024 * 1024 + 1, options: BRIEF })).status).toBe(413);
    expect((await user.create({ fileName: 'a.pdf', bytes: 40 * 1024 * 1024, options: BRIEF })).status).toBe(201);
    const huge = await user.create({ fileName: 'a.pdf', bytes: 1, options: BRIEF, pad: 'x'.repeat(17 * 1024) });
    expect(huge.status).toBe(413);
    expect((await workerApi().upload('j' + 'a'.repeat(20), { kind: 'video', bytes: 601 * 1024 * 1024 })).status).toBe(413);
  });

  it('queue full → 429 (queued + uploading ≥ MAX_QUEUED)', async () => {
    freshEnv({ MAX_QUEUED: '2' });
    const user = userApi(await session());
    await queuedJob(user); // queued
    expect((await user.create({ fileName: 'b.pdf', bytes: 10, options: BRIEF })).status).toBe(201); // uploading
    const full = await user.create({ fileName: 'c.pdf', bytes: 10, options: BRIEF });
    expect(full.status).toBe(429);
    expect(await body(full)).toEqual({ error: expect.any(String) });
  });

  it('create + cancel ×(MAX_QUEUED+1): a cancelled upload holds its slot until its URL dies', async () => {
    freshEnv({ MAX_QUEUED: '3' });
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-06-10T10:00:00Z'));
    const user = userApi(await session());
    for (let i = 0; i < 3; i++) {
      const created = await user.create({ fileName: `${i}.pdf`, bytes: 10, options: BRIEF });
      expect(created.status).toBe(201);
      expect((await body(await user.cancel((await body(created)).job.id))).job.status).toBe('cancelled');
    }
    expect((await user.create({ fileName: 'x.pdf', bytes: 10, options: BRIEF })).status).toBe(429);
    vi.setSystemTime(new Date('2026-06-10T11:00:01Z')); // the cancelled uploads' URLs have died
    expect((await user.create({ fileName: 'y.pdf', bytes: 10, options: BRIEF })).status).toBe(201);
  });

  it('MAX_QUEUED+3 parallel creates: exactly MAX_QUEUED get a slot', async () => {
    const user = userApi(await session());
    const results = await Promise.all(
      Array.from({ length: 8 + 3 }, (_, i) => user.create({ fileName: `${i}.pdf`, bytes: 10, options: BRIEF })),
    );
    const statuses = results.map((r) => r.status);
    expect(statuses.filter((s) => s === 201)).toHaveLength(8);
    expect(statuses.filter((s) => s === 429)).toHaveLength(3);
  });

  it('submit before upload → 409; complete without a video blob → 409', async () => {
    const user = userApi(await session());
    const { job } = await body(await user.create({ fileName: 'a.pdf', bytes: 10, options: BRIEF }));
    expect((await user.submit(job.id)).status).toBe(409);

    const queued = await queuedJob(user);
    expect((await user.submit(queued.id)).status).toBe(409); // already submitted
    const worker = workerApi();
    expect((await body(await worker.claim(30))).job.id).toBe(queued.id);
    const res = await worker.complete(queued.id, {
      costUsd: 1,
      video: { bytes: 10, seconds: 1, width: 1280, height: 720 },
      poster: false,
      report: null,
    });
    expect(res.status).toBe(409);
    expect((await body(await userApi(await session()).get(queued.id))).job.status).toBe('running');
  });

  it('storage choice: production without storage env → 503; dev-files 404 unless fs', async () => {
    const cookie = await session();
    freshEnv({ STORE: undefined });
    vi.stubEnv('NODE_ENV', 'production');
    try {
      const res = await userApi(cookie).status();
      expect(res.status).toBe(503);
      expect(await body(res)).toEqual({ error: 'Storage is not configured.' });
      expect((await workerApi().claim(30)).status).toBe(503);
    } finally {
      vi.unstubAllEnvs();
    }
    // STORE=cloud with its env present: the dev-files route is not served.
    freshEnv({ STORE: 'cloud', KV_REST_API_URL: 'https://example.invalid', KV_REST_API_TOKEN: 't', BLOB_READ_WRITE_TOKEN: 'vercel_blob_rw_x_y' });
    const url = `http://localhost:3000/api/dev-files/jobs/${'j' + 'a'.repeat(20)}/video.mp4?m=GET&e=9999999999999&sig=x`;
    expect((await devFetch(url)).status).toBe(404);
    // STORE=cloud without its env → 503
    freshEnv({ STORE: 'cloud' });
    expect((await workerApi().claim(30)).status).toBe(503);
  });

  it('dev-files answers 404 in production even with STORE=fs', async () => {
    const user = userApi(await session());
    const { upload } = await body(await user.create({ fileName: 'a.pdf', bytes: PDF_BYTES.length, options: BRIEF }));
    vi.stubEnv('NODE_ENV', 'production');
    try {
      expect((await devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES })).status).toBe(404);
    } finally {
      vi.unstubAllEnvs();
    }
    expect((await devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES })).status).toBe(200);
  });

  it('dev-files never replaces an input.pdf (like Blob allowOverwrite:false); worker uploads may be redone', async () => {
    const user = userApi(await session());
    const { upload } = await body(await user.create({ fileName: 'a.pdf', bytes: PDF_BYTES.length, options: BRIEF }));
    expect(upload.url).toContain('ow=0');
    expect((await devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES })).status).toBe(200);
    const again = await devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES });
    expect(again.status).toBe(409);
    expect(await body(again)).toEqual({ error: expect.any(String) });
    // the overwrite flag is signed: flipping it breaks the signature
    const flipped = upload.url.replace('ow=0', 'ow=1');
    expect((await devFetch(flipped, { method: 'PUT', headers: upload.headers, body: PDF_BYTES })).status).toBe(403);

    const job = await queuedJob(user, BRIEF, 'b.pdf');
    const worker = workerApi();
    await worker.claim(30);
    const v = await body(await worker.upload(job.id, { kind: 'video', bytes: MP4_BYTES.length }));
    for (let i = 0; i < 2; i++) {
      expect((await devFetch(v.url, { method: 'PUT', headers: v.headers, body: MP4_BYTES })).status).toBe(200);
    }
  });

  it('dev-files rejects tampered signatures, oversize uploads and other paths', async () => {
    const user = userApi(await session());
    const { upload } = await body(await user.create({ fileName: 'a.pdf', bytes: 10, options: BRIEF }));
    const tampered = upload.url.replace(/max=\d+/, 'max=999999999999');
    expect((await devFetch(tampered, { method: 'PUT', headers: upload.headers, body: PDF_BYTES })).status).toBe(403);
    freshEnv({ MAX_PDF_MB: '0.00001' }); // ~10 bytes
    const small = await body(await userApi(await session()).create({ fileName: 'a.pdf', bytes: 5, options: BRIEF }));
    expect((await devFetch(small.upload.url, { method: 'PUT', headers: small.upload.headers, body: PDF_BYTES })).status).toBe(413);
    const other = small.upload.url.replace('input.pdf', 'evil.html');
    expect((await devFetch(other, { method: 'PUT', headers: small.upload.headers, body: PDF_BYTES })).status).toBe(404);
  });
});

describe('5. housekeeping', () => {
  it('expires done jobs past expiresAt and deletes their blobs, at most once per IST day', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    const at = (s: string) => vi.setSystemTime(new Date(s));
    const files = () => getBackend().files;

    at('2026-03-01T04:00:00+05:30');
    const user = userApi(await session());
    const worker = workerApi();
    const a = await queuedJob(user, BRIEF, 'a.pdf');
    expect((await body(await worker.claim(30))).job.id).toBe(a.id);
    await finishJob(worker, a.id);

    at('2026-03-01T06:00:00+05:30');
    const b = await queuedJob(user, BRIEF, 'b.pdf');
    expect((await body(await worker.claim(30))).job.id).toBe(b.id);
    await finishJob(worker, b.id);

    // 14 days later, 05:00 IST: the day's first claim runs housekeeping; A is due, B is not yet.
    at('2026-03-15T05:00:00+05:30');
    await worker.claim(30);
    const aView = await body(await user.get(a.id));
    expect(aView.job.status).toBe('expired');
    expect(aView.media).toBeNull();
    expect(await files().head(`jobs/${a.id}/video.mp4`)).toBeNull();
    expect(await files().head(`jobs/${a.id}/poster.jpg`)).toBeNull();
    expect((await body(await user.get(b.id))).job.status).toBe('done');

    // 07:00 IST, same day: B is due now, but housekeeping already ran today.
    at('2026-03-15T07:00:00+05:30');
    await worker.claim(30);
    expect((await body(await user.get(b.id))).job.status).toBe('done');
    expect(await files().head(`jobs/${b.id}/video.mp4`)).not.toBeNull();

    // Next IST day (00:30 IST is still 2026-03-15 in UTC): runs again.
    at('2026-03-16T00:30:00+05:30');
    await worker.claim(30);
    expect((await body(await user.get(b.id))).job.status).toBe('expired');
    expect(await files().head(`jobs/${b.id}/video.mp4`)).toBeNull();
  });

  it('cancels uploads never submitted within the URL lifetime', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-04-01T10:00:00+05:30'));
    const user = userApi(await session());
    const { job } = await body(await user.create({ fileName: 'a.pdf', bytes: 10, options: BRIEF }));
    vi.setSystemTime(new Date('2026-04-02T10:00:00+05:30'));
    await workerApi().claim(30);
    const view = await body(await user.get(job.id));
    expect(view.job.status).toBe('cancelled');
    expect(view.job.message).toBe('The upload was not submitted in time.');
  });

  it('deletes a PDF PUT through a cancelled job\'s old upload URL once that URL has died', async () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date('2026-04-05T10:00:00+05:30'));
    const user = userApi(await session());
    const files = getBackend().files;
    const { job, upload } = await body(await user.create({ fileName: 'a.pdf', bytes: PDF_BYTES.length, options: BRIEF }));
    const put = () => devFetch(upload.url, { method: 'PUT', headers: upload.headers, body: PDF_BYTES });
    const input = `jobs/${job.id}/input.pdf`;
    expect((await put()).status).toBe(200);
    expect((await user.submit(job.id)).status).toBe(200);
    const kept = await queuedJob(user, DEEP, 'kept.pdf'); // still queued when its URL dies

    expect((await body(await user.cancel(job.id))).job.status).toBe('cancelled');
    expect(await files.head(input)).toBeNull();
    expect((await put()).status).toBe(200); // the old URL still works for its last minutes
    expect(await files.head(input)).not.toBeNull();

    vi.setSystemTime(new Date('2026-04-05T11:00:01+05:30')); // both upload URLs have died
    expect((await put()).status).toBe(403);
    expect(await body(await workerApi().claim(3))).toEqual({ job: null, pdfUrl: null }); // runs housekeeping
    expect(await files.head(input)).toBeNull();
    expect(await files.head(`jobs/${kept.id}/input.pdf`)).not.toBeNull();
  });

  it('reads a db.json written before the uploads set existed', async () => {
    const dir = freshEnv();
    const old = { jobs: {}, zsets: { queue: {}, uploading: {}, expiring: {} }, running: [], worker: null, counters: {}, markers: {} };
    writeFileSync(path.join(dir, 'db.json'), JSON.stringify(old));
    const user = userApi(await session());
    expect((await user.create({ fileName: 'a.pdf', bytes: 10, options: BRIEF })).status).toBe(201);
  });
});

function ACCESS(): string {
  return process.env.ACCESS_CODE!;
}
