// Job logic shared by both storage drivers: create, submit, cancel, claim, progress, complete,
// fail, housekeeping and status. Ownership rules:
//   - claim and cancel of a queued job both ZREM it from `queue`; only the remover owns it;
//   - every job write is an atomic read-modify-write (Store.updateJob), so a cancel request
//     can never be lost to a concurrent progress write.

import type { Backend } from './backend';
import { blobPath, CONTENT_TYPES, MAX_POSTER_BYTES, MAX_VIDEO_BYTES, type PresignedPut } from './files/types';
import { HttpError, isObject } from './http';
import { isJobId, newJobId } from './ids';
import { budgetFor, limits, maxPdfBytes, parseOptions, titleFromFileName } from './options';
import { DAY_MS, HOUR_MS, iso, istDay } from './time';
import type { Job, WorkerReport, WorkerState } from './types';
import {
  bad,
  cleanText,
  optionalInt,
  optionalMoney,
  optionalText,
  parseWorkerReport,
  requireBoolean,
  requireInt,
  requireNumber,
  requirePhase,
  requireString,
} from './validate';

export const UPLOAD_URL_MS = HOUR_MS; // presigned PUT lifetime; also how long `uploading` counts
export const MEDIA_URL_MS = 6 * HOUR_MS;
/** Signed media URLs are reused for 5 h, so a URL handed out still has ≥ 1 h to run. */
export const MEDIA_CACHE_S = 5 * 60 * 60;
export const PDF_URL_MS = 2 * HOUR_MS;
export const ONLINE_WINDOW_MS = 150_000;
export const MAX_LIST_IDS = 50;
const HK_MARKER_TTL_S = 2 * 24 * 60 * 60;

const notFound = () => new HttpError(404, 'No job with that id.');
const notRunning = () => new HttpError(409, 'This job is not running.');

const inputPath = (id: string) => blobPath(id, 'input.pdf');
const videoPath = (id: string) => blobPath(id, 'video.mp4');
const posterPath = (id: string) => blobPath(id, 'poster.jpg');
const mediaKey = (id: string) => `media:${id}`;

export interface MediaUrls {
  videoUrl: string;
  posterUrl: string | null;
}

/** Every `:id` route: an id that is not a well-formed job id is simply not found. */
export function requireJobId(id: string): string {
  if (!isJobId(id)) throw notFound();
  return id;
}

async function loadJob(b: Backend, id: string): Promise<Job> {
  const job = await b.store.getJob(id);
  if (!job) throw notFound();
  return job;
}

function cancelled(j: Job, now: number, message = 'Cancelled.'): Job {
  return { ...j, status: 'cancelled', cancelRequested: true, finishedAt: iso(now), message };
}

// ---------------------------------------------------------------- user endpoints

export async function createJob(
  b: Backend,
  body: Record<string, unknown>,
  base: string,
): Promise<{ job: Job; upload: PresignedPut }> {
  const fileName = requireString(body.fileName, 'fileName', 255);
  const bytes = body.bytes;
  if (typeof bytes !== 'number' || !Number.isInteger(bytes) || bytes <= 0) {
    throw bad('bytes must be the file size as a positive whole number.');
  }
  const options = parseOptions(body.options);
  const l = limits();
  if (bytes > maxPdfBytes()) throw new HttpError(413, `The PDF is larger than ${l.maxPdfMb} MB.`);

  const now = Date.now();
  const id = newJobId();
  // Reserve the slot before anything else, in one atomic step with the queue-full check, so
  // parallel creates cannot all pass the check. The slot is held until submit moves the job to
  // `queue`, or until its upload URL dies (UPLOAD_URL_MS): a cancelled upload keeps holding it.
  if (!(await b.store.reserveUpload(id, now, now - UPLOAD_URL_MS, l.maxQueued))) {
    throw new HttpError(429, 'The queue is full right now. Please try again later.');
  }

  const job: Job = {
    id,
    title: titleFromFileName(fileName),
    createdAt: iso(now),
    pdfBytes: bytes,
    options,
    budgetUsd: budgetFor(options.mode),
    status: 'uploading',
    phase: 'queued',
    message: 'Waiting for the PDF upload.',
    scenesDone: null,
    scenesTotal: null,
    costUsd: null,
    startedAt: null,
    finishedAt: null,
    cancelRequested: false,
    attempts: 0,
    video: null,
    report: null,
    error: null,
    expiresAt: null,
  };
  await b.store.putJob(job);
  // input.pdf is never overwritten: once a PDF is in place, the URL cannot swap it for another.
  const upload = await b.files.presignPut(
    inputPath(job.id),
    { contentType: CONTENT_TYPES['input.pdf'], maxBytes: maxPdfBytes(), validForMs: UPLOAD_URL_MS, allowOverwrite: false },
    base,
  );
  // The URL outlives a cancel or a finished job, so a PDF can still land after the job let go
  // of its input. Track every URL until it dies; housekeeping then removes what was left behind.
  // Scored after signing, so the score is never earlier than the URL's own expiry.
  await b.store.zAdd('uploads', id, Date.now() + UPLOAD_URL_MS);
  return { job, upload };
}

export async function submitJob(b: Backend, id: string): Promise<Job> {
  const job = await loadJob(b, id);
  if (job.status !== 'uploading') throw new HttpError(409, 'This job is not waiting for an upload.');
  const meta = await b.files.head(inputPath(id));
  if (!meta || meta.size === 0) throw new HttpError(409, 'The PDF has not been uploaded yet.');
  if (meta.size > maxPdfBytes()) {
    await b.files.del([inputPath(id)]);
    throw new HttpError(413, `The PDF is larger than ${limits().maxPdfMb} MB.`);
  }
  const res = await b.store.updateJob(id, (j) =>
    j.status === 'uploading'
      ? { ...j, status: 'queued', phase: 'queued', pdfBytes: meta.size, message: 'Waiting in the queue.' }
      : null,
  );
  if (!res) throw notFound();
  if (!res.changed) throw new HttpError(409, 'This job is not waiting for an upload.');
  // Into `queue` before out of `uploading`: the job must never briefly hold no slot at all.
  await b.store.zAdd('queue', id, Date.parse(res.job.createdAt));
  await b.store.zRem('uploading', id);
  return res.job;
}

export async function getJobView(
  b: Backend,
  id: string,
  base: string,
): Promise<{ job: Job; queuePosition: number | null; media: MediaUrls | null }> {
  const job = await loadJob(b, id);
  let queuePosition: number | null = null;
  if (job.status === 'queued') {
    const idx = (await b.store.zRange('queue')).indexOf(id);
    queuePosition = idx >= 0 ? idx + 1 : null;
  }
  const media = job.status === 'done' && job.video ? await mediaUrls(b, job, base) : null;
  return { job, queuePosition, media };
}

/** A done job's signed media URLs, signed once per MEDIA_CACHE_S rather than on every poll. */
async function mediaUrls(b: Backend, job: Job, base: string): Promise<MediaUrls> {
  const key = mediaKey(job.id);
  const raw = await b.store.getCached(key);
  if (raw !== null) {
    const hit = JSON.parse(raw) as MediaUrls & { base: string };
    // The fs driver's URLs are absolute on `base`; a request from another origin re-signs.
    if (hit.base === base) return { videoUrl: hit.videoUrl, posterUrl: hit.posterUrl };
  }
  const [videoUrl, posterUrl] = await Promise.all([
    b.files.presignGet(videoPath(job.id), MEDIA_URL_MS, base),
    job.video?.poster ? b.files.presignGet(posterPath(job.id), MEDIA_URL_MS, base) : Promise.resolve(null),
  ]);
  await b.store.setCached(key, JSON.stringify({ base, videoUrl, posterUrl }), MEDIA_CACHE_S);
  return { videoUrl, posterUrl };
}

/** `ids` is the raw comma-separated query value; unknown or malformed ids are skipped. */
export async function listJobs(b: Backend, ids: string | null): Promise<Job[]> {
  const wanted = [...new Set((ids ?? '').split(',').map((s) => s.trim()).filter(Boolean))];
  if (wanted.length > MAX_LIST_IDS) throw bad(`Ask for at most ${MAX_LIST_IDS} jobs at a time.`);
  const valid = wanted.filter(isJobId);
  return (await b.store.getJobs(valid)).filter((j): j is Job => j !== null);
}

export async function cancelJob(b: Backend, id: string): Promise<Job> {
  for (let attempt = 0; attempt < 3; attempt++) {
    const job = await loadJob(b, id);
    const now = Date.now();
    if (job.status === 'uploading') {
      const res = await b.store.updateJob(id, (j) => (j.status === 'uploading' ? cancelled(j, now) : null));
      if (res?.changed) {
        // It stays in `uploading`: its upload URL lives on, so it keeps its queue slot until the
        // URL dies and housekeeping drops the entry (else create + cancel would bypass the limit).
        await b.files.del([inputPath(id)]);
        return res.job;
      }
      continue; // it moved on (submitted or cancelled) meanwhile: look again
    }
    if (job.status === 'queued') {
      if (await b.store.zRem('queue', id)) {
        // We removed it from the queue, so we own it: no claimer can start it now.
        const res = await b.store.updateJob(id, (j) => (j.status === 'queued' ? cancelled(j, now) : null));
        await b.files.del([inputPath(id)]);
        if (res) return res.job;
        throw notFound();
      }
      // A claimer (or a submit still adding it) holds it: flag it; the claimer honours the flag.
    }
    if (job.status === 'queued' || job.status === 'running') {
      const res = await b.store.updateJob(id, (j) =>
        (j.status === 'queued' || j.status === 'running') && !j.cancelRequested
          ? { ...j, cancelRequested: true, message: 'Cancelling.' }
          : null,
      );
      if (!res) throw notFound();
      if (res.changed || res.job.cancelRequested || !['queued', 'running'].includes(res.job.status)) return res.job;
      continue;
    }
    return job; // done, failed, cancelled, expired: nothing to cancel
  }
  return loadJob(b, id);
}

// ---------------------------------------------------------------- worker endpoints

export async function storeHeartbeat(b: Backend, report: WorkerReport): Promise<WorkerState> {
  const worker: WorkerState = { ...report, lastSeen: iso(Date.now()) };
  await b.store.setWorker(worker);
  return worker;
}

export async function claimJob(
  b: Backend,
  report: WorkerReport,
  maxBudgetUsd: number,
  base: string,
): Promise<{ job: Job | null; pdfUrl: string | null }> {
  const now = Date.now();
  await storeHeartbeat(b, report);
  const marker = `hk:${istDay(now)}`;
  if (await b.store.setMarker(marker, HK_MARKER_TTL_S)) {
    try {
      await housekeeping(b, now);
    } catch (err) {
      // Give the day back so the next claim retries (each step is safe to redo), and still
      // answer this claim: a storage hiccup in housekeeping must not stop the worker.
      console.error('[studio] housekeeping failed; the next claim retries it', err);
      await b.store.clearMarker(marker).catch((e: unknown) => console.error('[studio] could not clear the housekeeping marker', e));
    }
  }
  const ids = await b.store.zRange('queue');
  if (ids.length === 0) return { job: null, pdfUrl: null };

  const jobs = await b.store.getJobs(ids);
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const snapshot = jobs[i];
    if (!snapshot || snapshot.status !== 'queued') {
      await b.store.zRem('queue', id); // dangling entry (record gone or already moved on)
      continue;
    }
    if (!(snapshot.budgetUsd <= maxBudgetUsd)) continue; // does not fit today's remaining budget
    if (!(await b.store.zRem('queue', id))) continue; // someone else (claim or cancel) won it

    const res = await b.store.updateJob(id, (j) => {
      if (j.status !== 'queued') return null;
      if (j.cancelRequested) return cancelled(j, now);
      return {
        ...j,
        status: 'running',
        phase: 'starting',
        startedAt: iso(now),
        attempts: j.attempts + 1,
        message: 'Starting.',
      };
    });
    if (!res?.changed) continue;
    if (res.job.status === 'cancelled') {
      await b.files.del([inputPath(id)]);
      continue;
    }
    await b.store.runningAdd(id);
    const pdfUrl = await b.files.presignGet(inputPath(id), PDF_URL_MS, base);
    return { job: res.job, pdfUrl };
  }
  return { job: null, pdfUrl: null };
}

/**
 * Expire done jobs past expiresAt (delete their video/poster, keep the record), cancel uploads
 * whose PUT URL died without a submit, and delete input PDFs that landed through an input URL
 * after its job stopped needing them. Run from claim until it succeeds once per IST day.
 */
export async function housekeeping(
  b: Backend,
  now: number = Date.now(),
): Promise<{ expired: string[]; abandoned: string[]; swept: string[] }> {
  const expired: string[] = [];
  for (const id of await b.store.zRangeByScore('expiring', -Infinity, now)) {
    const res = await b.store.updateJob(id, (j) =>
      j.status === 'done' && j.expiresAt !== null && Date.parse(j.expiresAt) <= now
        ? { ...j, status: 'expired', message: 'This video has expired.' }
        : null,
    );
    if (res && !res.changed && res.job.status === 'done') continue; // not due after all
    await b.files.del([videoPath(id), posterPath(id)]);
    await b.store.delCached(mediaKey(id));
    await b.store.zRem('expiring', id);
    if (res?.changed) expired.push(id);
  }

  const abandoned: string[] = [];
  for (const id of await b.store.zRangeByScore('uploading', -Infinity, now - UPLOAD_URL_MS)) {
    const res = await b.store.updateJob(id, (j) =>
      j.status === 'uploading' ? cancelled(j, now, 'The upload was not submitted in time.') : null,
    );
    if (res?.changed) {
      await b.files.del([inputPath(id)]);
      abandoned.push(id);
    }
    await b.store.zRem('uploading', id);
  }

  // Input URLs that have died. Nothing can be PUT through them any more, so an input.pdf whose
  // job is not queued or running (cancelled, finished, gone) is an orphan: delete it, in one
  // batch, before dropping the entries (a failed delete is retried on the next run). Runs after
  // the loop above, so an upload abandoned just now is already cancelled.
  const dead = await b.store.zRangeByScore('uploads', -Infinity, now);
  const deadJobs = dead.length > 0 ? await b.store.getJobs(dead) : [];
  const swept = dead.filter((_, i) => deadJobs[i]?.status !== 'queued' && deadJobs[i]?.status !== 'running');
  if (swept.length > 0) await b.files.del(swept.map(inputPath));
  for (const id of dead) await b.store.zRem('uploads', id);
  return { expired, abandoned, swept };
}

export async function runningJobs(b: Backend): Promise<Job[]> {
  const ids = await b.store.runningList();
  const jobs = await b.store.getJobs(ids);
  const out: Job[] = [];
  for (let i = 0; i < ids.length; i++) {
    const j = jobs[i];
    if (j && j.status === 'running') out.push(j);
    else await b.store.runningRemove(ids[i]); // self-heal a stale member
  }
  return out;
}

export async function workerJobView(b: Backend, id: string, base: string): Promise<{ job: Job; pdfUrl: string | null }> {
  const job = await loadJob(b, id);
  const pdf = await b.files.head(inputPath(id));
  return { job, pdfUrl: pdf ? await b.files.presignGet(inputPath(id), PDF_URL_MS, base) : null };
}

export async function reportProgress(b: Backend, id: string, body: Record<string, unknown>): Promise<{ cancelRequested: boolean }> {
  const phase = requirePhase(body.phase);
  const message = optionalText(body.message, 'message', 300);
  const scenesDone = optionalInt(body.scenesDone, 'scenesDone');
  const scenesTotal = optionalInt(body.scenesTotal, 'scenesTotal');
  const costUsd = optionalMoney(body.costUsd, 'costUsd');
  const worker = body.worker === undefined || body.worker === null ? null : parseWorkerReport(body.worker);

  const res = await b.store.updateJob(id, (j) => {
    if (j.status !== 'running') return null;
    const next: Job = { ...j, phase };
    if (message !== undefined && !j.cancelRequested) next.message = message;
    if (scenesDone !== undefined) next.scenesDone = scenesDone;
    if (scenesTotal !== undefined) next.scenesTotal = scenesTotal;
    if (costUsd !== undefined) next.costUsd = costUsd;
    return next;
  });
  if (!res) throw notFound();
  if (res.job.status !== 'running') throw notRunning();
  if (worker) await storeHeartbeat(b, worker);
  return { cancelRequested: res.job.cancelRequested };
}

export async function releaseInput(b: Backend, id: string): Promise<void> {
  await loadJob(b, id);
  await b.files.del([inputPath(id)]);
}

export async function workerUploadUrl(b: Backend, id: string, body: Record<string, unknown>, base: string): Promise<PresignedPut> {
  const kind = body.kind;
  if (kind !== 'video' && kind !== 'poster') throw bad('kind must be video or poster.');
  const bytes = requireInt(body.bytes, 'bytes', 1);
  const cap = kind === 'video' ? MAX_VIDEO_BYTES : MAX_POSTER_BYTES;
  if (bytes > cap) throw new HttpError(413, `The ${kind} is larger than ${cap / (1024 * 1024)} MB.`);
  const job = await loadJob(b, id);
  if (job.status !== 'running') throw notRunning();
  const name = kind === 'video' ? 'video.mp4' : 'poster.jpg';
  // Worker-only (bearer token) and redone on a retry, so these may replace an earlier upload.
  return b.files.presignPut(
    blobPath(id, name),
    { contentType: CONTENT_TYPES[name], maxBytes: cap, validForMs: HOUR_MS, allowOverwrite: true },
    base,
  );
}

function parseReport(v: unknown): Job['report'] {
  if (v === undefined || v === null) return null;
  if (!isObject(v)) throw bad('report must be an object.');
  return {
    runStatus: cleanText(requireString(v.runStatus, 'report.runStatus', 60), 60),
    scenesTotal: requireInt(v.scenesTotal, 'report.scenesTotal', 0, 10_000),
    scenesOk: requireInt(v.scenesOk, 'report.scenesOk', 0, 10_000),
    message: optionalText(v.message, 'report.message', 500) ?? null,
  };
}

export async function completeJob(b: Backend, id: string, body: Record<string, unknown>): Promise<Job> {
  const costUsd = optionalMoney(body.costUsd, 'costUsd');
  if (!isObject(body.video)) throw bad('video must be an object.');
  const v = body.video;
  const video = {
    bytes: requireInt(v.bytes, 'video.bytes', 1),
    seconds: requireNumber(v.seconds, 'video.seconds', 0.001, 24 * 3600),
    width: requireInt(v.width, 'video.width', 1, 10_000),
    height: requireInt(v.height, 'video.height', 1, 10_000),
  };
  const poster = requireBoolean(body.poster, 'poster');
  const report = parseReport(body.report);

  const job = await loadJob(b, id);
  if (job.status !== 'running') throw notRunning();
  const vmeta = await b.files.head(videoPath(id));
  if (!vmeta) throw new HttpError(409, 'The video has not been uploaded.');
  const hasPoster = poster && (await b.files.head(posterPath(id))) !== null;

  const now = Date.now();
  const expiresAtMs = now + limits().retentionDays * DAY_MS;
  const res = await b.store.updateJob(id, (j) =>
    j.status !== 'running'
      ? null
      : {
          ...j,
          status: 'done',
          phase: 'done',
          finishedAt: iso(now),
          expiresAt: iso(expiresAtMs),
          costUsd: costUsd ?? j.costUsd,
          video: { ...video, bytes: vmeta.size, poster: hasPoster },
          report,
          error: null,
          message: 'Your video is ready.',
        },
  );
  if (!res) throw notFound();
  if (!res.changed) throw notRunning();
  await b.store.runningRemove(id);
  await b.store.zAdd('expiring', id, expiresAtMs);
  await b.files.del([inputPath(id)]);
  return res.job;
}

export async function failJob(b: Backend, id: string, body: Record<string, unknown>): Promise<Job> {
  const costUsd = optionalMoney(body.costUsd, 'costUsd');
  const error = optionalText(body.error, 'error', 300) || 'The render failed.';
  const now = Date.now();
  const res = await b.store.updateJob(id, (j) => {
    if (j.status !== 'running') return null;
    const base = { ...j, finishedAt: iso(now), costUsd: costUsd ?? j.costUsd };
    return j.cancelRequested
      ? { ...base, status: 'cancelled', error: null, message: 'Cancelled.' }
      : { ...base, status: 'failed', error, message: error };
  });
  if (!res) throw notFound();
  if (!res.changed) throw notRunning();
  await b.store.runningRemove(id);
  await b.files.del([inputPath(id), videoPath(id), posterPath(id)]);
  return res.job;
}

// ---------------------------------------------------------------- status

export async function studioStatus(b: Backend) {
  const now = Date.now();
  const [worker, queueLength] = await Promise.all([b.store.getWorker(), b.store.zCard('queue')]);
  const l = limits();
  const today = istDay(now);
  const online = worker !== null && now - Date.parse(worker.lastSeen) <= ONLINE_WINDOW_MS;
  const budget =
    worker && worker.day === today
      ? { capUsd: worker.capUsd, spentTodayUsd: worker.spentTodayUsd, committedTodayUsd: worker.committedTodayUsd, day: today }
      : { capUsd: worker?.capUsd ?? l.dailyCapUsd, spentTodayUsd: 0, committedTodayUsd: 0, day: today };
  return {
    worker: {
      online,
      state: online ? worker.state : ('offline' as const),
      lastSeen: worker?.lastSeen ?? null,
      jobId: online ? worker.jobId : null,
    },
    budget,
    queue: { length: queueLength },
    limits: {
      maxPdfMb: l.maxPdfMb,
      briefBudgetUsd: l.briefBudgetUsd,
      deepBudgetUsd: l.deepBudgetUsd,
      retentionDays: l.retentionDays,
    },
  };
}
