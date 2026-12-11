# pdf2manim Studio (web)

The site, job API and file hand-off for pdf2manim. The spec is
[`docs/plans/web-studio.md`](../docs/plans/web-studio.md). Vercel hosts this app; the owner's
PC runs the render worker, which talks to the `/api/worker/*` endpoints.

## Local dev (fs drivers)

```bash
cd web
npm install
cp .env.example .env.local   # set ACCESS_CODE and WORKER_TOKEN_SHA256
npm run dev                  # http://localhost:3000
npm test -- --run            # vitest: route handlers on the fs drivers + the redis driver on a fake
```

With `STORE=fs` (the default outside production when no cloud env is set):

- Job state lives in `web/.data/db.json` (`DATA_DIR` overrides). It is gitignored.
- Files live in `web/.data/files/jobs/<id>/`. They are served by `/api/dev-files/...` through
  HMAC-signed, expiring URLs. That route answers 404 unless the fs driver is active, and
  always in a production build (`NODE_ENV=production`).
- Access is fail-closed even in dev: without `ACCESS_CODE`/`ACCESS_CODE_SHA256`, protected
  routes answer 503.

## Env vars

| Var | Purpose |
|---|---|
| `ACCESS_CODE` / `ACCESS_CODE_SHA256` | The shared access code (plain, or sha256 lowercase hex). Changing it signs everyone out. |
| `WORKER_TOKEN_SHA256` | sha256 (lowercase hex) of the worker's bearer token. |
| `STORE` | `fs` or `cloud`; see `.env.example` for the default rule. |
| `KV_REST_API_URL`, `KV_REST_API_TOKEN` (or `UPSTASH_REDIS_REST_*`) | Upstash Redis (cloud). |
| `BLOB_READ_WRITE_TOKEN` | Vercel Blob, private store (cloud). |
| `DATA_DIR`, `PUBLIC_URL` | fs driver only: the data folder, and the base URL for signed file links. |
| `MAX_PDF_MB` (40), `MAX_QUEUED` (8), `VIDEO_RETENTION_DAYS` (14), `DAILY_CAP_USD` (60), `BRIEF_BUDGET_USD` (4), `DEEP_BUDGET_USD` (30) | Limits, read per request. |

## How the worker connects

The worker's `worker.env` sets `STUDIO_URL` (this site's origin, e.g. `http://localhost:3000`
in dev) and `WORKER_TOKEN`. It calls the worker endpoints with
`Authorization: Bearer <WORKER_TOKEN>`. The server compares sha256 of the token with
`WORKER_TOKEN_SHA256`.

1. `POST /api/worker/claim` every 45 s while idle. It stores the heartbeat and returns
   `{job, pdfUrl}`; download the PDF from `pdfUrl`.
2. `POST /api/worker/jobs/:id/progress` while running. Stop when it answers
   `{cancelRequested: true}`.
3. `POST /api/worker/jobs/:id/upload` with `{kind, bytes}`. PUT the file to the returned `url`
   with **every** header in `headers`. Then `POST .../complete` (or `POST .../fail`).
4. `POST .../release-input` once the PDF is no longer needed.

The user's browser follows the same pattern: `POST /api/jobs` → PUT the PDF to `upload.url`
with `upload.headers` → `POST /api/jobs/:id/submit`.

## Notes for the pages

- **Session helpers.** `lib/auth.ts` exports `requireSession(nextPath)` for server
  components; it redirects to `/access?next=...`. It also exports `getSession()` and
  `getSessionFromRequest(req)`.
- **Errors.** Every error is `{error: "<sentence>"}` with a 4xx/5xx status.
- **Queue position.** `queuePosition` is 1-based (1 = next to run).
- **Media URLs.** `GET /api/jobs/:id` returns presigned media URLs (valid 6 h) only for
  `done` jobs. They are signed once and reused for 5 h, so every URL handed out has at least
  1 h left. Repeat calls are cheap, but there is still no need to poll finished jobs.
- **PDF upload is once only.** `upload.url` never replaces a PDF that is already there: a
  second PUT fails (409 on the dev route, an error from Blob). If a PUT may have landed
  before a retry, call `submit`; it checks that the file is there.
- **Queue slots.** A cancelled upload keeps its slot (`MAX_QUEUED`) until its upload URL
  expires, 1 h after create.
- **Worker routes on finished jobs.** Progress, upload, complete and fail answer 409
  `This job is not running.` for a job that is no longer running.
