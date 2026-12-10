# pdf2manim Studio: web app + PC render worker (spec)

## Why this shape

The pipeline (Manim, LaTeX, ffmpeg, Blender, hours per deep run) cannot run in a
Vercel Function. Vercel hosts the site, the job API and the files. The owner's
Windows PC runs a **worker** that claims jobs from the API, runs the pipeline CLI
with the owner's Gemini key (it stays in `keys.env` on the PC), and uploads the
finished video. One job at a time.

Access: anyone with a shared **access code**. Spend caps: **$30 per video**
(brief jobs keep the brief default of $4) and **$60 per day** across everyone.
The worker is the only spender and the only enforcer of both caps; the site
mirrors the numbers the worker reports.

## Hard constraints (Vercel Hobby)

- Function request and non-streamed response bodies: 4.5 MB. **No file bytes
  ever pass through a Function.** Browser uploads the PDF straight to Blob with a
  presigned PUT URL; the worker downloads/uploads with presigned URLs the API
  issues; the browser plays the video from a presigned GET URL.
- Function max duration 300 s; keep handlers short.
- Vercel Blob Hobby per month: 1 GB storage, 10k simple ops (cache-miss reads,
  head), 2k advanced ops (put, copy, list, TTL set, multipart part). Exceeding
  blocks Blob for 30 days. So: **job state is NOT in Blob** (it lives in Upstash
  Redis); Blob holds only `jobs/<id>/input.pdf`, `jobs/<id>/video.mp4` (a 720p
  web copy, single PUT, no multipart), `jobs/<id>/poster.jpg`. Never `list()`.
  Deletes are free: delete the PDF once the worker has it, delete videos after
  `VIDEO_RETENTION_DAYS` (default 14).

## Job model (JSON, shared by site and worker)

```ts
type Mode = 'brief' | 'deep';
type Voice = 'female' | 'male';          // CLI: --voice Sulafat | Charon
type Audience = 'high-school' | 'undergraduate' | 'graduate';
type JobStatus = 'uploading' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'expired';
type Phase = 'queued' | 'starting' | 'reading' | 'planning' | 'writing' | 'voicing'
           | 'animating' | 'rendering' | 'presenter' | 'finishing' | 'uploading' | 'done';

interface JobOptions {
  mode: Mode;
  voice: Voice;
  presenter: boolean;        // on-camera presenter clips between scenes
  objectShots: boolean;      // 3D object shots (Blender) for physical-craft scenes
  audience: Audience;
  targetMinutes: number | null;  // allowlist: brief [null,3,5,8], deep [null,15,20,30]
}

interface Job {
  id: string;                // 'j' + 20 chars [a-z2-7], crypto-random (100 bits)
  title: string;             // display only: PDF file name without .pdf, trimmed, max 120 chars
  createdAt: string;         // ISO-8601 UTC
  pdfBytes: number;
  options: JobOptions;
  budgetUsd: number;         // server-side: brief 4, deep 30 (env BRIEF_BUDGET_USD / DEEP_BUDGET_USD)
  status: JobStatus;
  phase: Phase;
  message: string | null;    // one human-readable line for the current state
  scenesDone: number | null;
  scenesTotal: number | null;
  costUsd: number | null;    // API spend so far (worker-reported)
  startedAt: string | null;
  finishedAt: string | null;
  cancelRequested: boolean;
  attempts: number;          // times claimed
  video: { bytes: number; seconds: number; width: number; height: number; poster: boolean } | null;
  report: { runStatus: string; scenesTotal: number; scenesOk: number; message: string | null } | null;
  error: string | null;
  expiresAt: string | null;  // set on done: finishedAt + VIDEO_RETENTION_DAYS
}

interface WorkerState {
  state: 'idle' | 'busy' | 'paused-cap';
  jobId: string | null;
  spentTodayUsd: number;      // settled spend today (IST day)
  committedTodayUsd: number;  // settled + reserved budgets of unfinished jobs started today
  capUsd: number;             // 60
  day: string;                // 'YYYY-MM-DD' in Asia/Kolkata
  version: string;
  lastSeen: string;           // set by the server when stored
}
```

Allowlists are enforced on both sides: the site rejects anything else (400), and
the worker maps each enum to fixed CLI arguments. **No free text from a user
ever reaches the CLI**; the PDF is saved as `input.pdf` under the job's folder.

## API contract

All bodies JSON. Errors: `{ "error": "<sentence>" }` with a 4xx/5xx status.

### User endpoints (need the `studio` session cookie, except POST /api/session)

| Method & path | Request | Response |
|---|---|---|
| POST /api/session | `{code}` | 200 `{ok:true}` + Set-Cookie; 401 wrong code; 429 after 8 failures per IP per 15 min |
| DELETE /api/session | | 200, cookie cleared |
| GET /api/status | | `{worker:{online, state:'idle'\|'busy'\|'paused-cap'\|'offline', lastSeen, jobId}, budget:{capUsd, spentTodayUsd, committedTodayUsd, day}, queue:{length}, limits:{maxPdfMb, briefBudgetUsd, deepBudgetUsd, retentionDays}}` — online = heartbeat within 150 s |
| POST /api/jobs | `{fileName, bytes, options}` | 201 `{job, upload:{url, method:'PUT', headers:{'content-type':'application/pdf'}}}`; 400 invalid; 413 too big (> MAX_PDF_MB, default 40); 429 queue full (queued+uploading ≥ MAX_QUEUED, default 8) |
| POST /api/jobs/:id/submit | | `{job}` status queued (verifies the PDF blob exists via head and its size ≤ limit); 409 if not 'uploading' |
| GET /api/jobs/:id | | `{job, queuePosition: number\|null, media: {videoUrl, posterUrl} \| null}` — presigned GET URLs valid 6 h, only when status done |
| GET /api/jobs?ids=a,b | max 50 ids | `{jobs: Job[]}` (unknown ids skipped) |
| POST /api/jobs/:id/cancel | | `{job}` — queued/uploading → cancelled (removed from queue, PDF deleted); running → cancelRequested=true |

### Worker endpoints (`Authorization: Bearer <WORKER_TOKEN>`; server compares sha256 to env `WORKER_TOKEN_SHA256`, timing-safe; 401 otherwise)

| Method & path | Request | Response |
|---|---|---|
| POST /api/worker/claim | `{worker: WorkerState-without-lastSeen, maxBudgetUsd}` | `{job: Job\|null, pdfUrl: string\|null}`. Stores the heartbeat. Picks the OLDEST queued job with `budgetUsd <= maxBudgetUsd` (so a $4 brief job can run when a $30 deep job does not fit today); sets status running, phase starting, startedAt, attempts+1. Atomic: only one claimer can win a job. pdfUrl = presigned GET (2 h). |
| POST /api/worker/heartbeat | `{worker}` | `{ok:true}` |
| GET /api/worker/jobs?status=running | | `{jobs: Job[]}` (restart recovery) |
| GET /api/worker/jobs/:id | | `{job, pdfUrl: string\|null}` (pdfUrl while the input still exists) |
| POST /api/worker/jobs/:id/progress | `{phase, message?, scenesDone?, scenesTotal?, costUsd?, worker?}` | `{cancelRequested: boolean}` |
| POST /api/worker/jobs/:id/release-input | | `{ok:true}` — deletes `jobs/<id>/input.pdf` |
| POST /api/worker/jobs/:id/upload | `{kind:'video'\|'poster', bytes}` | `{url, method:'PUT', headers:{'content-type':'video/mp4'\|'image/jpeg'}}` presigned PUT, 1 h, size-capped (video ≤ 600 MB, poster ≤ 5 MB) |
| POST /api/worker/jobs/:id/complete | `{costUsd, video:{bytes,seconds,width,height}, poster:boolean, report}` | `{job}` status done, phase done, finishedAt, expiresAt; 409 if the video blob is missing |
| POST /api/worker/jobs/:id/fail | `{costUsd, error}` | `{job}` → status 'cancelled' if cancelRequested else 'failed' |

Housekeeping: the claim handler, at most once per IST day (a stored marker),
deletes video/poster blobs of jobs whose `expiresAt` has passed and marks them
'expired'. Jobs stay in Redis (small).

## Worker behaviour (Python, runs on the PC)

- Config file `C:/Users/Parth/Documents/3B1B/worker.env` (gitignored via `*.env`):
  `STUDIO_URL`, `WORKER_TOKEN`; optional `WORK_DIR` (default
  `C:/Users/Parth/Documents/3B1B/output/web_jobs`), `DAILY_CAP_USD` (60),
  `MAX_JOB_BUDGET_USD` (30), `REPO_DIR` (checkout whose pipeline runs).
  Pipeline keys come from `C:/Users/Parth/Documents/3B1B/keys.env` read with
  `dotenv_values` and passed only in the subprocess env. Never log either file.
- Loop: when idle, `claim` every 45 s with `maxBudgetUsd = cap - committedToday`
  (state 'paused-cap' when that is below the smallest job budget, 4). When busy,
  `progress` at most every 30 s and on every phase change.
- Ledger `<WORK_DIR>/ledger.json`: per IST day, `reserved[jobId] = budget` at
  claim, replaced by `spent[jobId] = actual cost` when the job ends. Committed =
  spent + reserved. A job counts against the day it was claimed. Budget passed to
  the CLI = `min(job.budgetUsd, MAX_JOB_BUDGET_USD)`.
- Per job folder `<WORK_DIR>/<jobId>/`: `input.pdf`, `runs/`, `pipeline.log`,
  `state.json` (`{jobId, runDir, command, startedAt}`), `web.mp4`, `poster.jpg`.
- Command (cwd = REPO_DIR, the same Python interpreter):
  `python -c "from src.cli import main; main()" convert <job>/input.pdf -o <job>/runs
   --mode <mode> --quality high --voice <Sulafat|Charon> --audience <audience>
   --max-cost <budget> --preview-timeout 900 --render-timeout 3600`
  plus `--presenter gemini --approve-bridges` when presenter (and
  `--presenter-persona male` when voice male), `--object-shots auto
  --render-workers 2` when objectShots, `--target-minutes N` when set.
  Audience strings: 'high school', 'undergraduate', 'graduate'.
- Run dir = the folder under `<job>/runs/` that contains `run.json` (found by
  search once it appears; record it in state.json).
- Progress: tail `<runDir>/events.jsonl`. costUsd = sum of `actual_usd` over
  `api_call_finished`. Phase from the latest started task's `stage`:
  ocr→reading; lesson, creative_scaffold, shotspec, plan*→planning;
  narration, script_review, hook*, beat_fix→writing; tts→voicing;
  code_generation, preview, visual_qa, vision_repair, redesign*→animating;
  high_render, render3d*, composition→rendering; presenter*, bridge*→presenter;
  final_review, delivery*, final*→finishing; unknown → keep the last phase.
  scenesTotal = distinct scene_id of `code_generation` events; scenesDone =
  distinct scene_id with `task_finished` in `composition`.
- Exit 0 means delivered (PARTIAL_SUCCESS also exits 0); FAILED and
  PAUSED_BUDGET exit non-zero. Deliver only on exit 0 AND
  `<runDir>/final.mp4` passes ffprobe (video+audio, duration > 0). Then:
  web copy `ffmpeg -i final.mp4 -vf scale=-2:720,fps=30 -c:v libx264 -preset
  medium -crf 26 -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart
  web.mp4`; poster = one frame at 10% of the duration, scaled to 720p, JPEG.
  Upload both with the presigned PUT URLs, then `complete` with the report from
  the `run_finished` event (status, total_scenes, successful_scenes, message)
  and the settled cost. The full-quality `final.mp4` stays on the PC.
- Failure (non-zero exit, no valid video, exception): `fail` with a short
  user-facing error (last `Message:`/`Error:` line of pipeline.log, ≤ 300
  chars, with paths stripped) and the cost so far.
- Cancel: when `progress` answers `cancelRequested`, kill the whole process
  tree (`taskkill /PID <pid> /T /F` on Windows), then `fail` with "Cancelled".
- Restart: on start, `GET /api/worker/jobs?status=running`. For each: if
  state.json has a runDir → `python -c ... resume <runDir> --max-cost <budget>`;
  else if input.pdf exists or the API gives a pdfUrl → run convert again; else
  `fail` ("The renderer restarted before this job began. Please submit it
  again."). The ledger reservation is kept, never added twice.
- Release the input PDF blob after the run finishes (either way).
- The worker never deletes anything outside its WORK_DIR job folders.
