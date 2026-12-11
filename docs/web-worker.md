# pdf2manim Studio render worker

The Studio site (on Vercel) takes PDFs and queues jobs. This PC runs the worker:
it claims one job at a time, runs the pipeline CLI with the Gemini key from
`keys.env`, uploads a 720p web copy and a poster, and reports back. The worker is
the only spender and enforces both caps ($30 per video, $60 per IST day).

## Run it

```
python -m src.web_worker                  # poll forever
python -m src.web_worker --once           # recovery + one claim (a claimed job runs to the end), then exit
python -m src.web_worker --config PATH    # default C:/Users/Parth/Documents/3B1B/worker.env
```

Ctrl+C kills the running pipeline and exits. The job stays `running` on the
site, and the next start resumes it. On Windows the pipeline runs in a Job
Object that closes with the worker, so even a hard kill of the worker takes the
pipeline and everything it started (manim, ffmpeg, Blender) with it.

## worker.env

| Key | Default | |
|---|---|---|
| `STUDIO_URL` | required | https (http only for localhost) |
| `WORKER_TOKEN` | required | bearer token for `/api/worker/*` |
| `WORK_DIR` | `C:/Users/Parth/Documents/3B1B/output/web_jobs` | job folders, `ledger.json`, `worker.log` |
| `DAILY_CAP_USD` | 60 | per IST day (fixed +05:30) |
| `MAX_JOB_BUDGET_USD` | 30 | `--max-cost` = min(job budget, this) |
| `REPO_DIR` | this checkout | cwd of the pipeline |
| `KEYS_ENV` | `keys.env` next to worker.env | its values go only into the pipeline's environment |

Both files are gitignored (`*.env`) and never logged.

## What it writes

`<WORK_DIR>/<jobId>/`: `input.pdf`, `runs/<slug>/<timestamp>/` (the pipeline run,
`final.mp4` stays here), `pipeline.log`, `ffmpeg.log`, `state.json`
(`jobId, runDir, command, startedAt, pid`, plus `ended, outcome, body, cost`
once the job has ended), `web.mp4`, `poster.jpg`.

`<WORK_DIR>/ledger.json`: per IST day, `reserved[jobId]` (the budget, at claim)
and `spent[jobId]` (the settled cost, which replaces the reservation on the
same day even if the job ends after midnight). A job is settled only once the
site has accepted its `complete`/`fail`; until then the reservation stays. The
claim asks for at most `cap - (spent + reserved)`; below $4 the worker reports
`paused-cap` and only heartbeats.

`<WORK_DIR>/worker.log`: one line per state change. Secrets are redacted and URLs
cut to their host.

## Behaviour notes

- Progress goes out every 30 s and on each phase change. A heartbeat is sent only
  after 60 s with no other call to the API.
- The cost sent to the site is the larger of the sum of `actual_usd` over
  `events.jsonl` and `run_finished.cost_usd`.
- Failures send the last `Message:` line of `pipeline.log` (else the last
  `Error:` line), with paths reduced to file names, URLs to hosts, secrets
  redacted, and at most 300 characters.
- On restart, each job the site shows as running is resumed (`resume <runDir>`)
  when its run folder exists, converted again when the PDF is still available,
  and otherwise failed. A pipeline still alive from the last start (its pid in
  `state.json`, and its command line naming the job id) is killed first.
- No claim goes out until that list of running jobs has been read; a failed
  listing is retried each cycle.
- A job that ended but whose `complete`/`fail` didn't get through is never run
  again: the result is kept in `state.json` and sent again each cycle and at
  restart. A 4xx answer (other than 401/403/408/429) counts as final.
- A claim is sent once, never retried (a retry could take a second job). After a
  failed claim the worker lists the running jobs and recovers any it has no
  ledger entry for. Such a job runs only once its budget fits in today's room;
  until then the worker stays `paused-cap` and claims nothing.
- Code: `src/web_worker/` (`worker.py` is the loop). Tests:
  `tests/test_web_worker.py`.
