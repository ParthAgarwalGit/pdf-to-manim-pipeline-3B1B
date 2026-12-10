"""The worker: claim a job, run the pipeline CLI, report progress, deliver or fail.

Single-threaded. While the pipeline (or the web-copy ffmpeg, or an upload) runs,
the loop polls it and sends ``progress`` at most every ``progress_interval``
seconds and on every phase change; a heartbeat goes out only when nothing else
has reached the API for ``heartbeat_after`` seconds.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit

from . import __version__, media, process
from .api import ApiError, BlobClient, StudioApi, TransferError, as_dict
from .commands import (CLI_ENTRY, CommandBuilder, OptionError, describe, job_budget, money,
                       valid_job_id)
from .config import WorkerConfig, subprocess_env
from .ledger import Ledger, ist_day, write_json_atomic
from .progress import PHASE_MESSAGES, ProgressTracker
from .scrub import LOGGER_NAME, failure_text, for_user, url_host

log = logging.getLogger(LOGGER_NAME)

CANCELLED = "Cancelled"
RESTARTED_BEFORE_START = "The renderer restarted before this job began. Please submit it again."
UNSUPPORTED_OPTIONS = "This job has an option the renderer does not support."
OVER_CAP = "This job does not fit in today's spending limit. Please submit it again tomorrow."
PDF_DOWNLOAD_FAILED = "The PDF could not be downloaded. Please submit it again."
NOT_A_PDF = "The uploaded file is not a PDF."
NO_VIDEO = "The run finished without a playable video."
WEB_COPY_FAILED = "The video could not be converted for the web."
TOO_LARGE = "The video is too large to upload."
UPLOAD_FAILED = "The video could not be uploaded."
DELIVERY_FAILED = "The video could not be delivered."
UNEXPECTED = "The renderer hit an unexpected error."

MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_VIDEO_BYTES = 600 * 1024 * 1024
MAX_POSTER_BYTES = 5 * 1024 * 1024
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class Cancelled(Exception):
    """The site asked to cancel the running job."""


class JobFailed(Exception):
    """The job ends as failed; the message is the user-facing reason."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_time(value) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def find_run_dir(runs_root: Path) -> Optional[Path]:
    """The folder under ``runs/`` holding run.json (the newest, if a retry made several)."""
    if not runs_root.is_dir():
        return None
    found = [path for pattern in ("*/run.json", "*/*/run.json", "*/*/*/run.json")
             for path in runs_root.glob(pattern) if path.is_file()]
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime).parent


def inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
    except (ValueError, OSError):
        return False
    return True


def checked_url(url, what: str) -> str:
    """A presigned URL must be https (http only for a local test server)."""
    if not isinstance(url, str):
        raise TransferError(f"The {what} URL is missing")
    try:
        parts = urlsplit(url)
    except ValueError:
        raise TransferError(f"The {what} URL is not valid") from None
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS):
        return url
    raise TransferError(f"The {what} URL is not https")


class Worker:
    def __init__(self, config: WorkerConfig, *, api: Optional[StudioApi] = None,
                 blob: Optional[BlobClient] = None, commands: Optional[CommandBuilder] = None,
                 now: Callable[[], datetime] = utc_now,
                 monotonic: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.config = config
        self.api = api or StudioApi(config.studio_url, config.token)
        self.blob = blob or BlobClient()
        self.commands = commands or CommandBuilder(prefix=[config.python, "-c", CLI_ENTRY])
        self.now = now
        self.monotonic = monotonic
        self.sleep = sleep
        config.work_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(config.work_dir / "ledger.json")
        self.state = "idle"
        self.job_id: Optional[str] = None
        self.keys: dict[str, str] = config.keys()
        # Every value scrubbed from log lines and from what the site is sent.
        self.secret_values: list[str] = config.secrets()
        # monotonic time of the last claim/progress/heartbeat that was sent
        self.last_contact: Optional[float] = None

    def close(self) -> None:
        self.api.close()
        self.blob.close()

    # -- state ---------------------------------------------------------------
    def today(self) -> str:
        return ist_day(self.now())

    def room(self) -> float:
        """What today's cap still allows: cap - committed."""
        return round(self.config.daily_cap_usd - self.ledger.committed(self.today()), 2)

    def worker_state(self) -> dict:
        day = self.today()
        return {
            "state": self.state,
            "jobId": self.job_id,
            "spentTodayUsd": round(self.ledger.spent(day), 4),
            "committedTodayUsd": round(self.ledger.committed(day), 4),
            "capUsd": self.config.daily_cap_usd,
            "day": day,
            "version": __version__,
        }

    def set_state(self, state: str, job_id: Optional[str] = None) -> None:
        if (state, job_id) == (self.state, self.job_id):
            return
        self.state, self.job_id = state, job_id
        log.info("Worker is %s%s", state, f" with {job_id}" if job_id else "")

    def remember_url(self, url: str) -> None:
        """A presigned URL's query string is a credential: scrub it wherever it might show up."""
        try:
            query = urlsplit(url).query
        except ValueError:
            return
        if len(query) >= 8 and query not in self.secret_values:
            self.secret_values.append(query)

    def refresh_secrets(self) -> None:
        self.keys = self.config.keys()
        self.secret_values = self.config.secrets()

    # -- loop ----------------------------------------------------------------
    def run(self, once: bool = False) -> None:
        log.info("Worker %s started; jobs go to %s", __version__, self.config.work_dir)
        self.recover()
        if once:
            self.cycle()
            return
        next_claim = self.monotonic()
        while True:
            if self.monotonic() >= next_claim:
                ran = self.cycle()
                # After a job, look for the next one straight away.
                next_claim = self.monotonic() + (0.0 if ran else self.config.claim_interval)
            else:
                self.heartbeat_if_quiet()
            self.sleep(self.config.poll_interval)

    def cycle(self) -> bool:
        """One claim (or, when today's cap is used up, a heartbeat). True when a job ran."""
        room = self.room()
        if room < self.config.min_job_budget_usd:
            self.set_state("paused-cap")
            self.heartbeat_if_quiet()
            return False
        self.set_state("idle")
        self.last_contact = self.monotonic()
        try:
            reply = self.api.claim(self.worker_state(), room)
        except ApiError as exc:
            log.warning("Claim failed: %s", exc)
            return False
        job = reply.get("job")
        if not isinstance(job, dict):
            return False
        self.run_claimed(job, reply.get("pdfUrl"))
        return True

    def heartbeat_if_quiet(self) -> None:
        now = self.monotonic()
        if self.last_contact is not None and now - self.last_contact < self.config.heartbeat_after:
            return
        self.last_contact = now
        try:
            self.api.heartbeat(self.worker_state())
        except ApiError as exc:
            log.warning("Heartbeat failed: %s", exc)

    # -- jobs ----------------------------------------------------------------
    def reservation(self, job: dict) -> float:
        """min(job.budgetUsd, MAX_JOB_BUDGET_USD); 0 for a job whose budget is invalid (it fails)."""
        try:
            return job_budget(job, self.config.max_job_budget_usd)
        except OptionError:
            return 0.0

    def run_claimed(self, job: dict, pdf_url) -> None:
        job_id = job.get("id")
        if not valid_job_id(job_id):
            log.error("The API sent a job with an invalid id; ignoring it")
            return
        budget = self.reservation(job)
        over_cap = budget > self.room() + 1e-9
        self.ledger.reserve(job_id, budget, self.today())
        log.info("Claimed %s (%s, budget $%s)", job_id, describe(job.get("options")), money(budget))
        self.run_job(job, pdf_url=pdf_url, over_cap=over_cap)

    def recover(self) -> None:
        """Resume, restart or fail the jobs the site still shows as running on this worker."""
        try:
            jobs = self.api.running_jobs()
        except ApiError as exc:
            log.warning("Could not list running jobs: %s", exc)
            return
        if jobs:
            log.info("Recovering %d running job(s)", len(jobs))
        for job in jobs:
            self.recover_job(job)

    def recover_job(self, job: dict) -> None:
        job_id = job.get("id")
        if not valid_job_id(job_id):
            log.error("A running job has an invalid id; ignoring it")
            return
        started = parse_time(job.get("startedAt"))
        day = ist_day(started) if started else self.today()
        if self.ledger.reserve(job_id, self.reservation(job), day):
            log.info("%s: reserved its budget on %s (the ledger had no entry)", job_id, day)
        job_dir = self.config.work_dir / job_id
        run_dir = recorded_run_dir(job_dir)
        if run_dir is not None:
            log.info("%s: resuming the run in %s", job_id, run_dir)
            self.run_job(job, run_dir=run_dir)
            return
        pdf_url = None
        if not (job_dir / "input.pdf").is_file():
            try:
                pdf_url = self.api.job(job_id).get("pdfUrl")
            except ApiError as exc:
                log.warning("%s: could not fetch the job: %s", job_id, exc)
        log.info("%s: starting the run again", job_id)
        self.run_job(job, pdf_url=pdf_url)

    def run_job(self, job: dict, *, pdf_url=None, run_dir: Optional[Path] = None,
                over_cap: bool = False) -> None:
        """Run one job to the end: complete or fail it, release its PDF, settle the ledger.

        Ctrl+C (KeyboardInterrupt) kills the pipeline and leaves the job running on
        the site, unsettled, for recovery on the next start.
        """
        job_id = job["id"]
        self.set_state("busy", job_id)
        self.refresh_secrets()
        run = JobRun(self, job)
        try:
            if over_cap:
                raise JobFailed(OVER_CAP)
            run.execute(pdf_url, run_dir)
        except Cancelled:
            self.report_failure(run, CANCELLED)
        except JobFailed as exc:
            self.report_failure(run, str(exc))
        except Exception:
            log.exception("%s: unexpected error", job_id)
            self.report_failure(run, UNEXPECTED)
        try:
            self.api.release_input(job_id)
            log.info("%s: input PDF released", job_id)
        except ApiError as exc:
            log.warning("%s: could not release the input PDF: %s", job_id, exc)
        cost = run.cost
        day = self.ledger.settle(job_id, cost, self.today())
        log.info("%s: settled $%.4f on %s", job_id, cost, day)
        self.set_state("idle")

    def report_failure(self, run: "JobRun", reason: str) -> None:
        error = for_user(reason, self.secret_values) or UNEXPECTED
        log.info("%s: failed: %s", run.id, error)
        try:
            self.api.fail(run.id, round(run.cost, 4), error)
        except ApiError as exc:
            log.error("%s: could not report the failure: %s", run.id, exc)


def recorded_run_dir(job_dir: Path) -> Optional[Path]:
    """state.json's runDir when it is a run inside this job's runs/, else a search of runs/."""
    runs = job_dir / "runs"
    try:
        state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    raw = state.get("runDir") if isinstance(state, dict) else None
    if isinstance(raw, str) and raw:
        path = Path(raw)
        if inside(path, runs) and (path / "run.json").is_file():
            return path
    return find_run_dir(runs)


class JobRun:
    """One attempt at one job: prepare, run the pipeline, deliver."""

    def __init__(self, worker: Worker, job: dict):
        self.worker = worker
        self.config = worker.config
        self.job = job
        self.id: str = job["id"]
        self.dir = self.config.work_dir / self.id
        self.phase = "starting"
        self.run_dir: Optional[Path] = None
        self.tracker: Optional[ProgressTracker] = None
        self.child: Optional[subprocess.Popen] = None
        self.command: list[str] = []
        self.started_at = iso(worker.now())
        self.last_progress: Optional[float] = None
        self.log_start = 0

    @property
    def cost(self) -> float:
        return self.tracker.cost if self.tracker else 0.0

    # -- steps ---------------------------------------------------------------
    def execute(self, pdf_url, resume_dir: Optional[Path]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            command = self.prepare(pdf_url, resume_dir)
            code = self.run_pipeline(command)
            self.deliver(code)
        finally:
            if self.child is not None and self.child.poll() is None:
                log.info("%s: stopping the pipeline", self.id)
                process.kill_tree(self.child)

    def prepare(self, pdf_url, resume_dir: Optional[Path]) -> list[str]:
        try:
            budget = job_budget(self.job, self.config.max_job_budget_usd)
            if resume_dir is not None:
                self.found_run_dir(resume_dir)
                self.tracker.poll()
                command = self.worker.commands.resume(resume_dir, budget)
            else:
                # Validate every option before anything is downloaded or started.
                command = self.worker.commands.convert(self.dir, self.job.get("options"), budget)
        except OptionError as exc:
            log.warning("%s: unsupported option %s", self.id, exc)
            raise JobFailed(UNSUPPORTED_OPTIONS) from None
        if self.job.get("cancelRequested") is True:
            raise Cancelled()
        if resume_dir is None and not (self.dir / "input.pdf").is_file():
            if not pdf_url:
                raise JobFailed(RESTARTED_BEFORE_START)
            self.download(pdf_url)
        self.command = command
        self.write_state()
        return command

    def download(self, pdf_url) -> None:
        if isinstance(pdf_url, str):
            self.worker.remember_url(pdf_url)
        target = self.dir / "input.pdf"
        try:
            self.worker.blob.download(checked_url(pdf_url, "PDF"), target, MAX_PDF_BYTES)
        except TransferError as exc:
            log.warning("%s: %s", self.id, exc)
            raise JobFailed(PDF_DOWNLOAD_FAILED) from None
        with open(target, "rb") as handle:
            if handle.read(5) != b"%PDF-":
                raise JobFailed(NOT_A_PDF)
        log.info("%s: PDF downloaded (%.1f MB)", self.id, target.stat().st_size / 1e6)

    def run_pipeline(self, command: list[str]) -> int:
        log_path = self.dir / "pipeline.log"
        self.log_start = log_path.stat().st_size if log_path.is_file() else 0
        env = subprocess_env(self.config, self.worker.keys)
        with open(log_path, "ab") as output:
            self.child = process.start(command, cwd=self.config.repo_dir, env=env,
                                       stdout=output, stderr=subprocess.STDOUT)
            log.info("%s: pipeline %s started (pid %d)", self.id, command[len(self.worker.commands.prefix)],
                     self.child.pid)
            self.send_progress()
            while self.child.poll() is None:
                self.watch()
                self.worker.sleep(self.config.poll_interval)
        code = self.child.returncode
        self.watch(final=True)
        log.info("%s: pipeline exited with code %d", self.id, code)
        return code

    def deliver(self, code: int) -> None:
        if code != 0:
            reason = failure_text(self.dir / "pipeline.log", self.worker.secret_values, self.log_start)
            raise JobFailed(reason or f"The renderer stopped with exit code {code}.")
        final = self.run_dir / "final.mp4" if self.run_dir else None
        info = media.probe(final) if final else None
        if info is None:
            raise JobFailed(NO_VIDEO)
        self.set_phase("finishing", "Preparing the video for the web")
        try:
            web = media.make_web_copy(final, self.dir, self.tick)
        except media.MediaError as exc:
            log.warning("%s: %s", self.id, exc)
            raise JobFailed(WEB_COPY_FAILED) from None
        if web.bytes > MAX_VIDEO_BYTES:
            raise JobFailed(TOO_LARGE)
        poster = media.make_poster(final, info.seconds, self.dir, self.tick)
        if poster is not None and poster.stat().st_size > MAX_POSTER_BYTES:
            poster = None
        self.set_phase("uploading")
        try:
            self.upload("video", self.dir / "web.mp4")
        except TransferError as exc:
            log.warning("%s: %s", self.id, exc)
            raise JobFailed(UPLOAD_FAILED) from None
        poster_sent = False
        if poster is not None:
            try:
                self.upload("poster", poster)
                poster_sent = True
            except TransferError as exc:
                log.warning("%s: no poster: %s", self.id, exc)
        report = self.tracker.report(self.worker.secret_values) if self.tracker else None
        body = {
            "costUsd": round(self.cost, 4),
            "video": {"bytes": web.bytes, "seconds": web.seconds, "width": web.width, "height": web.height},
            "poster": poster_sent,
            "report": report,
        }
        try:
            self.worker.api.complete(self.id, body)
        except ApiError as exc:
            log.error("%s: complete failed: %s", self.id, exc)
            raise JobFailed(DELIVERY_FAILED) from None
        self.worker.last_contact = self.worker.monotonic()
        log.info("%s: done (%.0f s video, $%.4f)", self.id, web.seconds, self.cost)

    def upload(self, kind: str, path: Path) -> None:
        target = self.worker.api.upload_target(self.id, kind, path.stat().st_size)
        url = target.get("url")
        if isinstance(url, str):
            self.worker.remember_url(url)
        if str(target.get("method") or "PUT").upper() != "PUT":
            raise TransferError(f"The {kind} upload is not a PUT")
        headers = as_dict(target.get("headers"))
        if not any(str(name).lower() == "content-type" for name in headers):
            headers["content-type"] = "video/mp4" if kind == "video" else "image/jpeg"
        self.worker.blob.upload(checked_url(url, kind), path, headers, self.tick)
        log.info("%s: %s uploaded to %s", self.id, kind, url_host(url))

    # -- progress ------------------------------------------------------------
    def found_run_dir(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.tracker = ProgressTracker(run_dir / "events.jsonl", phase=self.phase)
        log.info("%s: run folder %s", self.id, run_dir)

    def watch(self, final: bool = False) -> None:
        """Poll the run: find its folder, read new events, send progress when due."""
        if self.run_dir is None:
            run_dir = find_run_dir(self.dir / "runs")
            if run_dir is not None:
                self.found_run_dir(run_dir)
                self.write_state()
        if self.tracker is None:
            if not final:
                self.tick()
            return
        self.tracker.poll()
        if final:
            return
        if self.tracker.phase != self.phase:
            self.set_phase(self.tracker.phase)
        else:
            self.tick()

    def set_phase(self, phase: str, message: Optional[str] = None) -> None:
        if phase != self.phase:
            log.info("%s: phase %s", self.id, phase)
        self.phase = phase
        self.send_progress(message)

    def tick(self) -> None:
        """Send progress when it is due; raises Cancelled when the site asked to cancel."""
        if (self.last_progress is None
                or self.worker.monotonic() - self.last_progress >= self.config.progress_interval):
            self.send_progress()

    def send_progress(self, message: Optional[str] = None) -> None:
        body: dict = {"phase": self.phase, "message": message or PHASE_MESSAGES.get(self.phase)}
        if self.tracker is not None:
            if self.tracker.scenes_total is not None:
                body["scenesTotal"] = self.tracker.scenes_total
                body["scenesDone"] = self.tracker.scenes_done
            body["costUsd"] = round(self.tracker.cost, 4)
        body["worker"] = self.worker.worker_state()
        self.last_progress = self.worker.last_contact = self.worker.monotonic()
        try:
            cancel = self.worker.api.progress(self.id, body)
        except ApiError as exc:
            log.warning("%s: progress failed: %s", self.id, exc)
            return
        if cancel:
            log.info("%s: cancel requested on the site", self.id)
            raise Cancelled()

    def write_state(self) -> None:
        write_json_atomic(self.dir / "state.json", {
            "jobId": self.id,
            "runDir": str(self.run_dir) if self.run_dir else None,
            "command": self.command,
            "startedAt": self.started_at,
        })
