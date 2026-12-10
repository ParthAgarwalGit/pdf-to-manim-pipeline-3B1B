"""The Studio render worker (src/web_worker), hermetic.

No network, no real pipeline, no Gemini: the Studio API and blob storage are an
in-memory fake behind httpx.MockTransport, and the pipeline is a small script
written to tmp that writes run.json and events.jsonl, makes a 2-second
final.mp4 with the real ffmpeg, prints Message: lines and exits with a chosen code.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
import pytest

from src.utils.ffmpeg_finder import get_ffmpeg
from src.web_worker import commands as cmd
from src.web_worker.api import ApiError, BlobClient, StudioApi
from src.web_worker.commands import CommandBuilder, OptionError
from src.web_worker.config import WorkerConfig
from src.web_worker.ledger import Ledger, ist_day
from src.web_worker.progress import ProgressTracker, phase_for_stage
from src.web_worker.scrub import close_logging, failure_text, for_user, setup_logging
from src.web_worker.worker import RESTARTED_BEFORE_START, Worker
from tests.media_helpers import needs_ffmpeg

API = "https://studio.example"
BLOB_HOST = "blob.example"
TOKEN = "wt_SECRET_worker_token_0123456789"
KEY_VALUE = "AIzaFAKE_keys_env_value_987654321"
QUERY = "sig=PRESIGNED_query_secret_42&exp=9"
JOB_A = "j" + "a" * 20
JOB_B = "j" + "b" * 20
JOB_C = "j" + "c" * 20
PDF = b"%PDF-1.4\n% fake test pdf\n%%EOF\n"
DAY = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)  # 11:30 IST on 2026-12-11

HAPPY_EVENTS = [
    {"event": "task_started", "stage": "ocr", "task_id": "ocr-enrichment"},
    {"event": "api_call_finished", "stage": "lesson", "actual_usd": 0.25},
    {"event": "task_started", "stage": "code_generation", "scene_id": "s1"},
    {"event": "task_started", "stage": "code_generation", "scene_id": "s2"},
    {"event": "api_call_finished", "stage": "code_generation", "scene_id": "s1", "actual_usd": 0.5},
    {"event": "task_finished", "stage": "composition", "scene_id": "s1"},
    {"event": "task_finished", "stage": "composition", "scene_id": "s2"},
    {"event": "run_finished", "status": "SUCCESS", "total_scenes": 2, "successful_scenes": 2,
     "message": "Done", "cost_usd": 0.8},
]


# ---------------------------------------------------------------------------
# The fake pipeline
# ---------------------------------------------------------------------------

FAKE_PIPELINE = r'''
import json, os, subprocess, sys, time
from pathlib import Path

control = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
args = sys.argv[2:]
Path(control["record"]).write_text(json.dumps({
    "args": args, "cwd": os.getcwd(),
    "env": {name: os.environ.get(name) for name in control.get("env_names", [])},
}), encoding="utf-8")
if args[0] == "convert":
    run_dir = Path(args[args.index("-o") + 1]) / "input" / "2026-12-11T06-00-00Z"
else:
    run_dir = Path(args[1])
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "run.json").write_text("{}", encoding="utf-8")
for event in control.get("events", []):
    with open(run_dir / "events.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
if control.get("video") == "good":
    subprocess.run([
        control["ffmpeg"], "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=2",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
        str(run_dir / "final.mp4"),
    ], check=True, capture_output=True)
elif control.get("video") == "garbage":
    (run_dir / "final.mp4").write_bytes(b"this is not a video")
for line in control.get("lines", []):
    print(line, flush=True)
if control.get("child_pid"):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(control["child_pid"]).write_text(str(child.pid), encoding="utf-8")
    time.sleep(60)
sys.exit(control.get("exit", 0))
'''


# ---------------------------------------------------------------------------
# The fake Studio API + blob storage
# ---------------------------------------------------------------------------

def make_job(job_id: str = JOB_A, budget: float = 30, **options) -> dict:
    opts = {"mode": "deep", "voice": "female", "presenter": False, "objectShots": False,
            "audience": "undergraduate", "targetMinutes": None}
    opts.update(options)
    return {
        "id": job_id, "title": "Notes", "createdAt": "2026-12-11T05:00:00Z", "pdfBytes": len(PDF),
        "options": opts, "budgetUsd": budget, "status": "queued", "phase": "queued",
        "message": None, "scenesDone": None, "scenesTotal": None, "costUsd": None,
        "startedAt": None, "finishedAt": None, "cancelRequested": False, "attempts": 0,
        "video": None, "report": None, "error": None, "expiresAt": None,
    }


class FakeStudio:
    """The worker endpoints of the contract, in memory, plus presigned blob GET/PUT."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.blobs: dict[str, dict] = {}  # blob path -> {"data", "content_type"}
        self.calls: list[dict] = []
        self.faults: dict[tuple[str, str], list] = {}
        self.cancel_when = lambda job: False

    # -- setup -------------------------------------------------------------
    def queue(self, job: dict, with_pdf: bool = True) -> dict:
        self.jobs[job["id"]] = job
        if with_pdf:
            self.blobs[f"/jobs/{job['id']}/input.pdf"] = {"data": PDF, "content_type": "application/pdf"}
        return job

    def running(self, job: dict, started: str = "2026-12-11T05:00:00Z", with_pdf: bool = False) -> dict:
        job.update(status="running", phase="starting", startedAt=started, attempts=1)
        return self.queue(job, with_pdf)

    # -- queries -----------------------------------------------------------
    def api_calls(self, suffix: str = "") -> list[dict]:
        return [c for c in self.calls if c["host"] != BLOB_HOST and c["path"].endswith(suffix)]

    def blob_calls(self, method: Optional[str] = None) -> list[dict]:
        return [c for c in self.calls if c["host"] == BLOB_HOST and (method is None or c["method"] == method)]

    def presigned(self, path: str) -> str:
        return f"https://{BLOB_HOST}{path}?{QUERY}"

    # -- transport -----------------------------------------------------------
    def handler(self, request: httpx.Request) -> httpx.Response:
        content = request.read()
        call = {"method": request.method, "host": request.url.host, "path": request.url.path,
                "headers": dict(request.headers), "body": None}
        if request.url.host != BLOB_HOST and content:
            call["body"] = json.loads(content)
        self.calls.append(call)
        planned = self.faults.get((request.method, request.url.path))
        if planned:
            fault = planned.pop(0)
            if fault == "network":
                raise httpx.ConnectError(f"connection failed for {request.url}", request=request)
            if fault == "lost":  # the server acts on it, then the reply never arrives
                self.route(request, call["body"] or {})
                raise httpx.ReadError(f"connection reset for {request.url}", request=request)
            return httpx.Response(fault, json={"error": "Injected failure."})
        if request.url.host == BLOB_HOST:
            return self.blob(request, content)
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "Unauthorized."})
        return self.route(request, call["body"] or {})

    def blob(self, request: httpx.Request, content: bytes) -> httpx.Response:
        path = request.url.path
        if request.method == "GET":
            stored = self.blobs.get(path)
            return httpx.Response(200, content=stored["data"]) if stored else httpx.Response(404)
        if request.method == "PUT":
            self.blobs[path] = {"data": content, "content_type": request.headers.get("content-type")}
            return httpx.Response(200)
        return httpx.Response(405)

    def route(self, request: httpx.Request, body: dict) -> httpx.Response:
        path, method = request.url.path, request.method
        parts = path.strip("/").split("/")  # api, worker, ...
        if method == "POST" and path == "/api/worker/claim":
            for job in self.jobs.values():
                if job["status"] == "queued" and job["budgetUsd"] <= body["maxBudgetUsd"]:
                    job.update(status="running", phase="starting", startedAt="2026-12-11T06:00:00Z",
                               attempts=job["attempts"] + 1)
                    return httpx.Response(200, json={
                        "job": job, "pdfUrl": self.presigned(f"/jobs/{job['id']}/input.pdf")})
            return httpx.Response(200, json={"job": None, "pdfUrl": None})
        if method == "POST" and path == "/api/worker/heartbeat":
            return httpx.Response(200, json={"ok": True})
        if method == "GET" and path == "/api/worker/jobs":
            status = request.url.params.get("status")
            return httpx.Response(200, json={"jobs": [j for j in self.jobs.values() if j["status"] == status]})
        job = self.jobs.get(parts[3]) if len(parts) >= 4 else None
        if job is None:
            return httpx.Response(404, json={"error": "No such job."})
        action = parts[4] if len(parts) == 5 else None
        if method == "GET" and action is None:
            pdf = f"/jobs/{job['id']}/input.pdf"
            return httpx.Response(200, json={"job": job, "pdfUrl": self.presigned(pdf) if pdf in self.blobs else None})
        if action == "progress":
            job.update({k: v for k, v in body.items() if k != "worker"})
            if self.cancel_when(job):
                job["cancelRequested"] = True
            return httpx.Response(200, json={"cancelRequested": job["cancelRequested"]})
        if action == "release-input":
            self.blobs.pop(f"/jobs/{job['id']}/input.pdf", None)
            return httpx.Response(200, json={"ok": True})
        if action == "upload":
            name = {"video": "video.mp4", "poster": "poster.jpg"}[body["kind"]]
            kind = {"video": "video/mp4", "poster": "image/jpeg"}[body["kind"]]
            return httpx.Response(200, json={"url": self.presigned(f"/jobs/{job['id']}/{name}"),
                                             "method": "PUT", "headers": {"content-type": kind}})
        if action == "complete":
            if f"/jobs/{job['id']}/video.mp4" not in self.blobs:
                return httpx.Response(409, json={"error": "The video is missing."})
            job.update(status="done", phase="done", costUsd=body["costUsd"], video=body["video"],
                       report=body["report"])
            return httpx.Response(200, json={"job": job})
        if action == "fail":
            job.update(status="cancelled" if job["cancelRequested"] else "failed",
                       error=body["error"], costUsd=body["costUsd"])
            return httpx.Response(200, json={"job": job})
        return httpx.Response(404, json={"error": "Unknown route."})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class Harness:
    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.work = tmp_path / "work"
        self.repo = tmp_path / "repo"
        self.repo.mkdir()
        self.keys_env = tmp_path / "keys.env"
        self.keys_env.write_text(f"GEMINI_API_KEY={KEY_VALUE}\nFLAG=1\n", encoding="utf-8")
        self.script = tmp_path / "fake_pipeline.py"
        self.script.write_text(FAKE_PIPELINE, encoding="utf-8")
        self.control_path = tmp_path / "control.json"
        self.record = tmp_path / "record.json"
        self.studio = FakeStudio()
        self.now = DAY
        self.config = WorkerConfig(
            studio_url=API, token=TOKEN, work_dir=self.work, repo_dir=self.repo,
            keys_env=self.keys_env, claim_interval=0.05, progress_interval=0.2,
            heartbeat_after=0.5, poll_interval=0.05,
        )
        self.control()
        self._worker: Optional[Worker] = None

    def control(self, **values) -> None:
        payload = {"record": str(self.record), "ffmpeg": get_ffmpeg(),
                   "env_names": ["GEMINI_API_KEY", "WORKER_TOKEN"], "exit": 0}
        payload.update(values)
        self.control_path.write_text(json.dumps(payload), encoding="utf-8")

    @property
    def worker(self) -> Worker:
        if self._worker is None:
            transport = httpx.MockTransport(self.studio.handler)
            api = StudioApi(API, TOKEN, transport=transport, pauses=(0, 0, 0), sleep=lambda _s: None)
            blob = BlobClient(transport=transport, pauses=(0, 0, 0), sleep=lambda _s: None)
            builder = CommandBuilder(prefix=[sys.executable, str(self.script), str(self.control_path)])
            self._worker = Worker(self.config, api=api, blob=blob, commands=builder, now=lambda: self.now)
            setup_logging(self.work, lambda: self._worker.secret_values)
        return self._worker

    def restart(self) -> Worker:
        """A new worker process: a fresh Worker over the same WORK_DIR and the same site."""
        if self._worker is not None:
            self._worker.close()
            close_logging()
            self._worker = None
        return self.worker

    def recorded(self) -> dict:
        return json.loads(self.record.read_text(encoding="utf-8"))

    def state(self, job_id: str = JOB_A) -> dict:
        return json.loads((self.job_dir(job_id) / "state.json").read_text(encoding="utf-8"))

    def worker_log(self) -> str:
        close_logging()
        return (self.work / "worker.log").read_text(encoding="utf-8")

    def job_dir(self, job_id: str = JOB_A) -> Path:
        return self.work / job_id

    def ledger(self) -> Ledger:
        return Ledger(self.work / "ledger.json")

    def seed_ledger(self, days: dict) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / "ledger.json").write_text(json.dumps({"days": days}), encoding="utf-8")


@pytest.fixture
def h(tmp_path, monkeypatch):
    # The worker's own environment holds the token; it must not reach the pipeline.
    monkeypatch.setenv("WORKER_TOKEN", TOKEN)
    harness = Harness(tmp_path)
    yield harness
    if harness._worker is not None:
        harness._worker.close()
    close_logging()


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---------------------------------------------------------------------------
# 1. Option mapping
# ---------------------------------------------------------------------------

BASE = {"mode": "brief", "voice": "female", "presenter": False, "objectShots": False,
        "audience": "undergraduate", "targetMinutes": None}


def _convert(budget: float = 4, **changes) -> list[str]:
    return CommandBuilder(prefix=["PY"]).convert(Path("W") / JOB_A, {**BASE, **changes}, budget)


def test_convert_command_has_the_fixed_arguments():
    job_dir = Path("W") / JOB_A
    assert _convert() == [
        "PY", "convert", str(job_dir / "input.pdf"), "-o", str(job_dir / "runs"),
        "--mode", "brief", "--quality", "high", "--voice", "Sulafat", "--audience", "undergraduate",
        "--max-cost", "4", "--preview-timeout", "900", "--render-timeout", "3600",
    ]


def _value(command: list[str], flag: str) -> Optional[str]:
    return command[command.index(flag) + 1] if flag in command else None


@pytest.mark.parametrize("changes, flag, expected", [
    ({"mode": "deep"}, "--mode", "deep"),
    ({"mode": "brief"}, "--mode", "brief"),
    ({"voice": "female"}, "--voice", "Sulafat"),
    ({"voice": "male"}, "--voice", "Charon"),
    ({"audience": "high-school"}, "--audience", "high school"),
    ({"audience": "undergraduate"}, "--audience", "undergraduate"),
    ({"audience": "graduate"}, "--audience", "graduate"),
    ({"targetMinutes": 3}, "--target-minutes", "3"),
    ({"targetMinutes": 8}, "--target-minutes", "8"),
    ({"mode": "deep", "targetMinutes": 20}, "--target-minutes", "20"),
    ({"mode": "deep", "targetMinutes": 30}, "--target-minutes", "30"),
])
def test_each_enum_maps_to_its_arguments(changes, flag, expected):
    assert _value(_convert(**changes), flag) == expected


def test_presenter_object_shots_and_target_minutes_extras():
    plain = _convert()
    for flag in ("--presenter", "--approve-bridges", "--presenter-persona", "--object-shots",
                 "--render-workers", "--target-minutes"):
        assert flag not in plain
    female = _convert(presenter=True)
    assert female[-2:] == ["gemini", "--approve-bridges"] and female[-3] == "--presenter"
    assert "--presenter-persona" not in female
    male = _convert(presenter=True, voice="male")
    assert male[male.index("--presenter"):] == [
        "--presenter", "gemini", "--approve-bridges", "--presenter-persona", "male"]
    shots = _convert(objectShots=True)
    assert shots[shots.index("--object-shots"):] == ["--object-shots", "auto", "--render-workers", "2"]
    everything = _convert(presenter=True, voice="male", objectShots=True, targetMinutes=5)
    assert everything[everything.index("--presenter"):] == [
        "--presenter", "gemini", "--approve-bridges", "--presenter-persona", "male",
        "--object-shots", "auto", "--render-workers", "2", "--target-minutes", "5"]


def test_budget_is_the_job_budget_capped_at_max_job_budget():
    assert cmd.job_budget({"budgetUsd": 4}, 30) == 4
    assert cmd.job_budget({"budgetUsd": 30}, 30) == 30
    assert cmd.job_budget({"budgetUsd": 45}, 30) == 30
    assert _value(_convert(budget=cmd.job_budget({"budgetUsd": 45}, 30)), "--max-cost") == "30"
    for bad in (None, "30", True, 0, -1):
        with pytest.raises(OptionError):
            cmd.job_budget({"budgetUsd": bad}, 30)


def test_resume_takes_only_max_cost():
    run_dir = Path("W") / JOB_A / "runs" / "input" / "t"
    assert CommandBuilder(prefix=["PY"]).resume(run_dir, 30) == ["PY", "resume", str(run_dir), "--max-cost", "30"]


@pytest.mark.parametrize("changes", [
    {"mode": "epic"}, {"voice": "robot"}, {"voice": "Charon"}, {"audience": "high school"},
    {"audience": "graduate --max-cost 999"}, {"presenter": "yes"}, {"objectShots": 1},
    {"targetMinutes": 7}, {"targetMinutes": 20}, {"mode": "deep", "targetMinutes": 5},
    {"targetMinutes": True}, {"targetMinutes": "5"},
])
def test_options_outside_the_allowlist_are_refused(changes):
    with pytest.raises(OptionError):
        _convert(**changes)


def test_bad_enum_fails_the_job_without_starting_a_process(h):
    h.studio.queue(make_job(JOB_A, budget=4, mode="brief", voice="robot"))
    assert h.worker.cycle() is True
    fails = h.studio.api_calls("/fail")
    assert len(fails) == 1 and fails[0]["body"] == {
        "costUsd": 0, "error": "This job has an option the renderer does not support."}
    assert not h.record.exists()  # the fake pipeline never ran
    assert not (h.job_dir() / "input.pdf").exists()
    assert h.studio.jobs[JOB_A]["status"] == "failed"
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.0}}


def test_job_with_an_invalid_id_is_never_used(h):
    bad = "../../evil" + "a" * 12
    h.studio.queue(make_job(bad, budget=4))
    h.worker.cycle()
    assert not h.studio.api_calls("/fail") and not h.studio.api_calls("/progress")
    assert sorted(p.name for p in h.work.iterdir()) == ["worker.log"]
    assert not h.record.exists()


# ---------------------------------------------------------------------------
# 2. The ledger cap
# ---------------------------------------------------------------------------

def test_ist_day_uses_a_fixed_plus_0530_offset():
    assert ist_day(datetime(2026, 12, 10, 18, 29, 59, tzinfo=timezone.utc)) == "2026-12-10"
    assert ist_day(datetime(2026, 12, 10, 18, 30, 0, tzinfo=timezone.utc)) == "2026-12-11"


def test_claim_asks_for_what_is_left_under_the_cap(h):
    h.seed_ledger({"2026-12-11": {"reserved": {JOB_B: 30.0}, "spent": {JOB_C: 26.0}}})
    h.worker.cycle()
    claims = h.studio.api_calls("/claim")
    assert len(claims) == 1
    assert claims[0]["body"]["maxBudgetUsd"] == 4
    worker = claims[0]["body"]["worker"]
    assert worker["state"] == "idle" and worker["committedTodayUsd"] == 56
    assert worker["spentTodayUsd"] == 26 and worker["capUsd"] == 60 and worker["day"] == "2026-12-11"
    assert "lastSeen" not in worker


def test_no_claim_when_less_than_a_brief_budget_is_left(h):
    h.seed_ledger({"2026-12-11": {"reserved": {JOB_B: 30.0}, "spent": {JOB_C: 27.0}}})
    h.studio.queue(make_job(JOB_A, budget=4, mode="brief"))
    assert h.worker.cycle() is False
    assert not h.studio.api_calls("/claim")
    beats = h.studio.api_calls("/heartbeat")
    assert len(beats) == 1 and beats[0]["body"]["worker"]["state"] == "paused-cap"
    assert beats[0]["body"]["worker"]["committedTodayUsd"] == 57


def test_a_new_ist_day_resets_the_cap(h):
    h.seed_ledger({"2026-12-11": {"reserved": {}, "spent": {JOB_B: 57.0}}})
    h.worker.cycle()
    assert not h.studio.api_calls("/claim")
    h.now = datetime(2026, 12, 11, 18, 30, tzinfo=timezone.utc)  # midnight IST
    h.worker.cycle()
    claim = h.studio.api_calls("/claim")[-1]["body"]
    assert claim["maxBudgetUsd"] == 60 and claim["worker"]["day"] == "2026-12-12"
    assert claim["worker"]["committedTodayUsd"] == 0


def test_settling_replaces_the_reservation_on_the_reservation_day(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json")
    assert ledger.reserve(JOB_A, 30, "2026-12-11") is True
    assert ledger.committed("2026-12-11") == 30 and ledger.spent("2026-12-11") == 0
    assert ledger.settle(JOB_A, 7.25, "2026-12-12") == "2026-12-11"  # ended after midnight
    reread = Ledger(tmp_path / "ledger.json")
    assert reread.days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 7.25}}
    assert reread.committed("2026-12-11") == 7.25 and reread.committed("2026-12-12") == 0
    assert not list(tmp_path.glob("*.tmp"))  # the atomic write left nothing behind


def test_reserve_never_books_a_job_twice(tmp_path):
    ledger = Ledger(tmp_path / "ledger.json")
    ledger.reserve(JOB_A, 30, "2026-12-10")
    assert ledger.reserve(JOB_A, 30, "2026-12-11") is False
    ledger.settle(JOB_A, 2, "2026-12-11")
    assert ledger.reserve(JOB_A, 30, "2026-12-11") is False
    assert ledger.committed("2026-12-11") == 0 and ledger.committed("2026-12-10") == 2


# ---------------------------------------------------------------------------
# 3. Progress parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage, phase", [
    ("ocr", "reading"), ("source_extraction", "reading"),
    ("lesson", "planning"), ("creative_scaffold", "planning"), ("shotspec", "planning"),
    ("plan", "planning"), ("planner_check", "planning"), ("object_shots", "planning"),
    ("narration", "writing"), ("script_review", "writing"), ("hook", "writing"),
    ("hook_rewrite", "writing"), ("beat_fix", "writing"),
    ("tts", "voicing"),
    ("code_generation", "animating"), ("preview", "animating"), ("visual_qa", "animating"),
    ("vision_repair", "animating"), ("redesign", "animating"), ("redesign_preview", "animating"),
    ("high_render", "rendering"), ("render3d", "rendering"), ("render3d_blender", "rendering"),
    ("object_render", "rendering"), ("composition", "rendering"),
    ("presenter", "presenter"), ("presenter_clip", "presenter"), ("bridge", "presenter"),
    ("bridges", "presenter"),
    ("final_review", "finishing"), ("delivery", "finishing"), ("delivery_check", "finishing"),
    ("final", "finishing"), ("finalize", "finishing"),
    ("mystery", None), ("", None), (None, None),
])
def test_phase_mapping(stage, phase):
    assert phase_for_stage(stage) == phase


def _append(path: Path, text: str) -> None:
    with open(path, "a", encoding="utf-8", newline="") as handle:
        handle.write(text)


def test_tracker_reads_phase_cost_scenes_and_waits_for_a_partial_line(tmp_path):
    events = tmp_path / "events.jsonl"
    tracker = ProgressTracker(events)
    tracker.poll()  # no file yet
    assert tracker.phase == "starting" and tracker.cost == 0 and tracker.scenes_total is None
    lines = [
        {"event": "task_started", "stage": "ocr"},
        {"event": "api_call_finished", "stage": "lesson", "actual_usd": 0.5},
        {"event": "task_started", "stage": "code_generation", "scene_id": "s1"},
        {"event": "api_call_finished", "stage": "code_generation", "scene_id": "s1", "actual_usd": 0.25},
        {"event": "task_started", "stage": "code_generation", "scene_id": "s2"},
        {"event": "task_finished", "stage": "code_generation", "scene_id": "s2"},
        {"event": "task_started", "stage": "code_generation", "scene_id": "s3"},
        {"event": "task_finished", "stage": "composition", "scene_id": "s1"},
        {"event": "task_finished", "stage": "composition", "scene_id": "s1"},
        {"event": "task_failed", "stage": "composition", "scene_id": "s2"},
        {"event": "api_call_finished", "stage": "tts", "actual_usd": None},
        {"event": "task_started", "stage": "something_new"},  # unknown keeps the phase
    ]
    _append(events, "".join(json.dumps(line) + "\n" for line in lines) + "not json\n")
    tracker.poll()
    assert tracker.phase == "animating"
    assert tracker.cost == pytest.approx(0.75)
    assert (tracker.scenes_total, tracker.scenes_done) == (3, 1)
    trailing = json.dumps({"event": "api_call_finished", "stage": "tts", "actual_usd": 1.0})
    _append(events, trailing[:20])
    tracker.poll()
    assert tracker.cost == pytest.approx(0.75)  # half a line counts for nothing yet
    _append(events, trailing[20:] + "\n" + json.dumps({"event": "task_started", "stage": "tts"}) + "\n")
    tracker.poll()
    assert tracker.cost == pytest.approx(1.75) and tracker.phase == "voicing"
    assert tracker.report() is None


def test_settled_cost_is_the_larger_of_call_sum_and_run_finished(tmp_path):
    events = tmp_path / "events.jsonl"
    _append(events, json.dumps({"event": "api_call_finished", "actual_usd": 2.0}) + "\n"
            + json.dumps({"event": "run_finished", "status": "PAUSED_BUDGET", "cost_usd": 1.5,
                          "total_scenes": 4, "successful_scenes": 1,
                          "message": r"Budget used up in C:\Users\x\run\costs.json"}) + "\n")
    tracker = ProgressTracker(events)
    tracker.poll()
    assert tracker.cost == 2.0
    assert tracker.report() == {"runStatus": "PAUSED_BUDGET", "scenesTotal": 4, "scenesOk": 1,
                                "message": "Budget used up in costs.json"}
    _append(events, json.dumps({"event": "run_finished", "status": "SUCCESS", "cost_usd": 3.5,
                                "total_scenes": 4, "successful_scenes": 4, "message": "ok"}) + "\n")
    tracker.poll()
    assert tracker.cost == 3.5 and tracker.report()["runStatus"] == "SUCCESS"


def test_user_text_drops_paths_urls_and_secrets():
    text = (r"Scene s2 failed in C:\Users\Parth\Documents\3B1B\output\web_jobs\x\scene.py and "
            "/home/p/work/runs/a/b.log; see https://studio.example/api/x?token=abc and key "
            + KEY_VALUE)
    assert for_user(text, [KEY_VALUE]) == (
        "Scene s2 failed in scene.py and b.log; see studio.example and key [redacted]")
    assert len(for_user("x" * 1000)) == 300


def test_failure_text_prefers_the_last_message_line(tmp_path):
    log = tmp_path / "pipeline.log"
    log.write_text("old\nMessage: first\nError: e1\nMessage:      the real reason\n"
                   "Error: Conversion failed; inspect the run report.\n", encoding="utf-8")
    assert failure_text(log) == "the real reason"
    log.write_text("Traceback...\nError: only an error\n", encoding="utf-8")
    assert failure_text(log) == "only an error"
    log.write_text("nothing useful\n", encoding="utf-8")
    assert failure_text(log) is None


# ---------------------------------------------------------------------------
# 4. Happy path
# ---------------------------------------------------------------------------

@needs_ffmpeg
def test_happy_path_delivers_the_video(h):
    h.control(events=HAPPY_EVENTS, video="good", lines=["Status:       SUCCESS", "Message:      Done"])
    h.studio.queue(make_job(JOB_A, budget=45, presenter=True, voice="male"))
    h.worker.run(once=True)

    claim = h.studio.api_calls("/claim")[0]["body"]
    assert claim["maxBudgetUsd"] == 60
    # The PDF came from the presigned URL, with no bearer token sent to the blob host.
    assert (h.job_dir() / "input.pdf").read_bytes() == PDF
    for call in h.studio.blob_calls():
        assert "authorization" not in call["headers"]
    for call in h.studio.api_calls():
        assert call["headers"]["authorization"] == f"Bearer {TOKEN}"

    record = h.recorded()
    assert record["args"][:5] == ["convert", str(h.job_dir() / "input.pdf"), "-o", str(h.job_dir() / "runs"),
                                  "--mode"]
    assert _value(record["args"], "--max-cost") == "30"
    assert record["args"][-5:] == ["--presenter", "gemini", "--approve-bridges", "--presenter-persona", "male"]
    assert Path(record["cwd"]).resolve() == h.repo.resolve()
    assert record["env"] == {"GEMINI_API_KEY": KEY_VALUE, "WORKER_TOKEN": None}

    state = json.loads((h.job_dir() / "state.json").read_text(encoding="utf-8"))
    run_dir = h.job_dir() / "runs" / "input" / "2026-12-11T06-00-00Z"
    assert state["jobId"] == JOB_A and Path(state["runDir"]) == run_dir
    assert state["command"][-len(record["args"]):] == record["args"] and state["startedAt"]

    for name in ("web.mp4", "poster.jpg"):
        assert (h.job_dir() / name).stat().st_size > 0
    puts = {c["path"]: c for c in h.studio.blob_calls("PUT")}
    assert puts[f"/jobs/{JOB_A}/video.mp4"]["headers"]["content-type"] == "video/mp4"
    assert puts[f"/jobs/{JOB_A}/poster.jpg"]["headers"]["content-type"] == "image/jpeg"
    assert h.studio.blobs[f"/jobs/{JOB_A}/video.mp4"]["data"] == (h.job_dir() / "web.mp4").read_bytes()
    uploads = [c["body"] for c in h.studio.api_calls("/upload")]
    assert uploads == [{"kind": "video", "bytes": (h.job_dir() / "web.mp4").stat().st_size},
                       {"kind": "poster", "bytes": (h.job_dir() / "poster.jpg").stat().st_size}]

    complete = h.studio.api_calls("/complete")[0]["body"]
    assert complete["costUsd"] == 0.8
    assert complete["poster"] is True
    assert complete["report"] == {"runStatus": "SUCCESS", "scenesTotal": 2, "scenesOk": 2, "message": "Done"}
    video = complete["video"]
    assert video["bytes"] == (h.job_dir() / "web.mp4").stat().st_size
    assert video["height"] == 720 and video["width"] == 960 and 1.8 <= video["seconds"] <= 2.2
    assert h.studio.jobs[JOB_A]["status"] == "done"

    progress = [c["body"] for c in h.studio.api_calls("/progress")]
    assert progress[0]["phase"] == "starting" and progress[0]["worker"]["state"] == "busy"
    phases = [p["phase"] for p in progress]
    assert "finishing" in phases and phases[-1] == "uploading"
    assert any(p.get("scenesTotal") == 2 and p.get("scenesDone") == 2 for p in progress)

    paths = [c["path"] for c in h.studio.api_calls()]
    assert paths.index(f"/api/worker/jobs/{JOB_A}/release-input") > paths.index(f"/api/worker/jobs/{JOB_A}/complete")
    assert f"/jobs/{JOB_A}/input.pdf" not in h.studio.blobs
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.8}}
    assert h.worker.state == "idle" and h.worker.job_id is None
    assert not h.studio.api_calls("/fail")


@needs_ffmpeg
@pytest.mark.parametrize("events, scenes, cost", [
    (HAPPY_EVENTS[:-1], 2, 0.75),  # scenes from the tracker
    ([], 0, 0),                    # nothing tracked: zeros
])
def test_missing_run_finished_sends_a_fallback_report(h, events, scenes, cost):
    h.control(events=events, video="good")
    h.studio.queue(make_job(JOB_A, budget=4, mode="brief"))
    h.worker.run(once=True)
    complete = h.studio.api_calls("/complete")[0]["body"]
    assert complete["report"] == {"runStatus": "UNKNOWN", "scenesTotal": scenes, "scenesOk": scenes,
                                  "message": None}
    assert complete["costUsd"] == cost
    assert h.studio.jobs[JOB_A]["status"] == "done"


# ---------------------------------------------------------------------------
# 5./6. Failures
# ---------------------------------------------------------------------------

def test_exit_1_fails_with_the_message_line_and_cost_so_far(h):
    reason = rf"Scene s2 failed to render {h.tmp}\work\{JOB_A}\runs\input\t\scenes\s2\scene.py"
    h.control(events=HAPPY_EVENTS[:5], exit=1, lines=[
        "Status:       FAILED", f"Run:          {h.tmp}\\work\\{JOB_A}\\runs\\input\\t",
        f"Message:      {reason}", "Error: Conversion failed; inspect the run report."])
    h.studio.queue(make_job(JOB_A, budget=30))
    h.worker.run(once=True)
    fail = h.studio.api_calls("/fail")
    assert len(fail) == 1
    assert fail[0]["body"] == {"costUsd": 0.75, "error": "Scene s2 failed to render scene.py"}
    assert not h.studio.api_calls("/upload") and not h.studio.blob_calls("PUT")
    assert not h.studio.api_calls("/complete")
    assert not (h.job_dir() / "web.mp4").exists()
    assert h.studio.api_calls("/release-input")
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.75}}


def test_exit_1_without_message_falls_back_to_the_error_line(h):
    h.control(exit=1, lines=["Error: API budget exhausted; resume with a higher --max-cost."])
    h.studio.queue(make_job(JOB_A))
    h.worker.run(once=True)
    assert h.studio.api_calls("/fail")[0]["body"]["error"] == (
        "API budget exhausted; resume with a higher --max-cost.")


@pytest.mark.parametrize("video", [None, "garbage"])
def test_exit_0_without_a_valid_final_video_fails(h, video):
    h.control(events=HAPPY_EVENTS, video=video, exit=0, lines=["Message:      Done"])
    h.studio.queue(make_job(JOB_A))
    h.worker.run(once=True)
    fail = h.studio.api_calls("/fail")
    assert len(fail) == 1
    assert fail[0]["body"] == {"costUsd": 0.8, "error": "The run finished without a playable video."}
    assert not h.studio.api_calls("/upload") and not h.studio.api_calls("/complete")
    assert h.ledger().days["2026-12-11"]["spent"] == {JOB_A: 0.8}


@needs_ffmpeg
def test_video_without_audio_is_not_delivered(h, tmp_path):
    from src.web_worker import media

    silent = tmp_path / "silent.mp4"
    subprocess.run([get_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=160x120:rate=10:duration=1", "-pix_fmt", "yuv420p", str(silent)],
                   check=True, capture_output=True)
    assert media.probe(silent) is None
    assert media.probe(tmp_path / "missing.mp4") is None


# ---------------------------------------------------------------------------
# 7. Cancel
# ---------------------------------------------------------------------------

def test_cancel_kills_the_process_tree_and_fails_with_cancelled(h):
    child_pid = h.tmp / "child.pid"
    h.control(events=HAPPY_EVENTS[:3], child_pid=str(child_pid))
    h.studio.cancel_when = lambda job: child_pid.exists()
    h.studio.queue(make_job(JOB_A))
    started = time.monotonic()
    h.worker.run(once=True)
    assert time.monotonic() - started < 30  # the fake pipeline would sleep 60 s
    fail = h.studio.api_calls("/fail")
    assert len(fail) == 1 and fail[0]["body"]["error"] == "Cancelled"
    assert fail[0]["body"]["costUsd"] == 0.25
    assert h.studio.jobs[JOB_A]["status"] == "cancelled"
    pid = int(child_pid.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(pid)
    assert h.ledger().days["2026-12-11"]["spent"] == {JOB_A: 0.25}
    assert h.studio.api_calls("/release-input")


def test_ctrl_c_kills_the_tree_and_leaves_the_job_for_recovery(h):
    child_pid = h.tmp / "child.pid"
    h.control(events=HAPPY_EVENTS[:3], child_pid=str(child_pid))
    h.studio.queue(make_job(JOB_A))

    def sleep(seconds):
        if child_pid.exists():
            raise KeyboardInterrupt
        time.sleep(seconds)

    h.worker.sleep = sleep
    with pytest.raises(KeyboardInterrupt):
        h.worker.run(once=True)
    pid = int(child_pid.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _alive(pid)
    assert not h.studio.api_calls("/fail") and not h.studio.api_calls("/release-input")
    assert h.studio.jobs[JOB_A]["status"] == "running"
    assert h.ledger().days["2026-12-11"] == {"reserved": {JOB_A: 30.0}, "spent": {}}
    state = json.loads((h.job_dir() / "state.json").read_text(encoding="utf-8"))
    assert state["runDir"]  # recovery will resume this run


# ---------------------------------------------------------------------------
# 8. Recovery
# ---------------------------------------------------------------------------

def test_recovery_resumes_a_recorded_run_without_reserving_again(h):
    run_dir = h.job_dir() / "runs" / "input" / "2026-12-10T18-00-00Z"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text("{}", encoding="utf-8")
    _append(run_dir / "events.jsonl", json.dumps({"event": "api_call_finished", "actual_usd": 3.0}) + "\n")
    (h.job_dir() / "state.json").write_text(json.dumps({
        "jobId": JOB_A, "runDir": str(run_dir), "command": [], "startedAt": "2026-12-10T18:00:00Z"}),
        encoding="utf-8")
    # Reserved by the worker just before midnight IST; the site stamped startedAt just after,
    # so a second reservation would land on the 11th.
    h.seed_ledger({"2026-12-10": {"reserved": {JOB_A: 30.0}, "spent": {}}})
    h.studio.running(make_job(JOB_A), started="2026-12-10T18:30:01Z")
    h.control(events=[{"event": "api_call_finished", "actual_usd": 1.0}], exit=1,
              lines=["Message:      Still failing"])
    h.worker.run(once=True)
    assert h.recorded()["args"] == ["resume", str(run_dir), "--max-cost", "30"]
    fail = h.studio.api_calls("/fail")[0]["body"]
    assert fail == {"costUsd": 4.0, "error": "Still failing"}  # events.jsonl read from byte 0
    ledger = h.ledger()
    assert ledger.days["2026-12-10"] == {"reserved": {}, "spent": {JOB_A: 4.0}}
    assert ledger.committed("2026-12-11") == 0
    assert h.studio.api_calls("/claim")  # then the normal claim cycle


def test_recovery_without_a_run_converts_again_from_the_pdf_url(h):
    h.studio.running(make_job(JOB_A, budget=4, mode="brief"), with_pdf=True)
    h.control(exit=1, lines=["Message:      stop here"])
    h.worker.recover()
    assert h.studio.api_calls(f"/jobs/{JOB_A}")[0]["method"] == "GET"
    args = h.recorded()["args"]
    assert args[0] == "convert" and args[1] == str(h.job_dir() / "input.pdf")
    assert _value(args, "--max-cost") == "4"
    assert (h.job_dir() / "input.pdf").read_bytes() == PDF
    # No ledger entry existed, so recovery reserved once (today, where it fit), then settled.
    assert h.ledger().days == {"2026-12-11": {"reserved": {}, "spent": {JOB_A: 0.0}}}


def test_recovery_with_neither_a_run_nor_a_pdf_fails_the_job(h):
    h.studio.running(make_job(JOB_A))
    h.worker.recover()
    fail = h.studio.api_calls("/fail")
    assert len(fail) == 1 and fail[0]["body"] == {"costUsd": 0, "error": RESTARTED_BEFORE_START}
    assert RESTARTED_BEFORE_START == ("The renderer restarted before this job began. "
                                      "Please submit it again.")
    assert not h.record.exists()
    assert h.ledger().days["2026-12-11"]["spent"] == {JOB_A: 0.0}


def test_no_claim_until_the_running_jobs_have_been_listed(h):
    h.studio.running(make_job(JOB_A))  # no run, no PDF: recovery fails it
    h.studio.queue(make_job(JOB_B, budget=4, mode="brief"))
    h.studio.faults[("GET", "/api/worker/jobs")] = [503] * 4
    h.control(exit=1, lines=["Message:      stop here"])
    h.worker.run(once=True)
    assert len(h.studio.api_calls("/api/worker/jobs")) == 4
    assert not h.studio.api_calls("/claim") and not h.studio.api_calls("/fail")
    assert h.studio.jobs[JOB_B]["status"] == "queued"
    h.worker.cycle()  # the next cycle lists the running jobs, recovers A, then claims
    paths = [c["path"] for c in h.studio.api_calls()]
    assert paths.index(f"/api/worker/jobs/{JOB_A}/fail") < paths.index("/api/worker/claim")
    assert h.studio.jobs[JOB_A]["error"] == RESTARTED_BEFORE_START
    assert h.studio.jobs[JOB_B]["status"] == "failed"  # claimed and run


# ---------------------------------------------------------------------------
# 8b. A result the site never got: keep the reservation, send it again, never rerun
# ---------------------------------------------------------------------------

def test_an_unreported_failure_keeps_its_reservation_and_is_sent_again_not_rerun(h):
    # A ($30) fails after spending $0.75 while the site can't take the fail call.
    h.control(events=HAPPY_EVENTS[:5], exit=1, lines=["Message:      Scene s2 broke"])
    h.studio.queue(make_job(JOB_A, budget=30))
    h.studio.faults[("POST", f"/api/worker/jobs/{JOB_A}/fail")] = [503] * 8
    h.worker.run(once=True)
    assert len(h.studio.api_calls(f"{JOB_A}/fail")) == 4  # the try and its 3 retries
    assert h.studio.jobs[JOB_A]["status"] == "running"
    # The $30 stays booked: freeing $29.25 now would let a resumed A spend it again.
    assert h.ledger().days["2026-12-11"] == {"reserved": {JOB_A: 30.0}, "spent": {}}
    state = h.state()
    assert state["ended"] is True and state["outcome"] == "failed"
    assert state["body"] == {"costUsd": 0.75, "error": "Scene s2 broke"} and state["cost"] == 0.75

    # The loop tries again (still down) and only claims what is left beside the $30.
    h.record.unlink()
    h.worker.cycle()
    assert len(h.studio.api_calls(f"{JOB_A}/fail")) == 8
    assert h.studio.api_calls("/claim")[-1]["body"]["maxBudgetUsd"] == 30

    # Next start: the site still shows A running. It is reported, not resumed.
    h.restart().recover()
    assert not h.record.exists()  # the pipeline never ran again
    assert h.studio.api_calls(f"{JOB_A}/fail")[-1]["body"] == {"costUsd": 0.75, "error": "Scene s2 broke"}
    assert h.studio.jobs[JOB_A]["status"] == "failed"
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.75}}


@needs_ffmpeg
def test_an_unreported_delivery_is_completed_again_never_failed_or_rerun(h):
    h.control(events=HAPPY_EVENTS, video="good")
    h.studio.queue(make_job(JOB_A, budget=30))
    h.studio.faults[("POST", f"/api/worker/jobs/{JOB_A}/complete")] = [503] * 4
    h.worker.run(once=True)
    assert not h.studio.api_calls("/fail")
    assert h.studio.jobs[JOB_A]["status"] == "running"
    assert h.ledger().days["2026-12-11"] == {"reserved": {JOB_A: 30.0}, "spent": {}}
    sent = h.studio.api_calls("/complete")[0]["body"]
    state = h.state()
    assert state["ended"] is True and state["outcome"] == "done" and state["body"] == sent

    h.record.unlink()
    h.worker.cycle()  # the loop sends complete again
    assert h.studio.jobs[JOB_A]["status"] == "done"
    assert h.studio.api_calls("/complete")[-1]["body"] == sent
    assert not h.record.exists() and not h.studio.api_calls("/fail")
    assert len(h.studio.blob_calls("PUT")) == 2  # video + poster, uploaded once
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.8}}


@needs_ffmpeg
def test_a_delivery_the_site_refuses_fails_the_job(h):
    h.control(events=HAPPY_EVENTS, video="good")
    h.studio.queue(make_job(JOB_A, budget=30))
    h.studio.faults[("POST", f"/api/worker/jobs/{JOB_A}/complete")] = [409]
    h.worker.run(once=True)
    assert len(h.studio.api_calls("/complete")) == 1
    fail = h.studio.api_calls("/fail")
    assert len(fail) == 1 and fail[0]["body"] == {"costUsd": 0.8, "error": "The video could not be delivered."}
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.8}}


# ---------------------------------------------------------------------------
# 8c. Claims: sent once; a job a lost claim took is recovered within the cap
# ---------------------------------------------------------------------------

def test_a_claim_is_sent_once_and_the_job_a_lost_reply_took_is_recovered(h):
    h.studio.queue(make_job(JOB_A, budget=4, mode="brief"))
    h.studio.queue(make_job(JOB_B, budget=4, mode="brief"))
    h.studio.faults[("POST", "/api/worker/claim")] = ["lost"]  # the server takes A; the reply is lost
    h.control(exit=1, lines=["Message:      stop here"])
    ran = h.worker.cycle()
    assert len(h.studio.api_calls("/claim")) == 1  # never retried, so no second job was taken
    assert h.studio.jobs[JOB_B]["status"] == "queued" and ran is False
    assert len(h.studio.api_calls("/api/worker/jobs")) == 2  # at start, and after the failed claim
    # A showed up as running with no ledger entry: booked, then run.
    assert h.recorded()["args"][0] == "convert"
    assert h.studio.api_calls(f"{JOB_A}/fail")[0]["body"]["error"] == "stop here"
    assert h.ledger().days["2026-12-11"] == {"reserved": {}, "spent": {JOB_A: 0.0}}


def test_a_recovered_job_with_no_ledger_entry_waits_until_it_fits(h):
    h.seed_ledger({"2026-12-11": {"reserved": {}, "spent": {JOB_C: 50.0}}})  # $10 left today
    h.studio.running(make_job(JOB_A, budget=30), with_pdf=True)
    h.studio.queue(make_job(JOB_B, budget=4, mode="brief"))
    h.control(exit=1, lines=["Message:      stop here"])
    h.worker.run(once=True)
    assert not h.record.exists() and not h.studio.api_calls("/fail")  # A did not run
    assert not h.studio.api_calls("/claim")  # and B waits behind it
    assert h.worker.state == "paused-cap"
    assert h.studio.api_calls("/heartbeat")[-1]["body"]["worker"]["state"] == "paused-cap"
    assert h.ledger().committed("2026-12-11") == 50
    h.worker.cycle()  # still no room
    assert not h.record.exists() and not h.studio.api_calls("/claim")
    h.now = datetime(2026, 12, 11, 18, 30, tzinfo=timezone.utc)  # midnight IST
    h.worker.cycle()
    assert h.studio.api_calls(f"{JOB_A}/fail")[0]["body"]["error"] == "stop here"
    paths = [c["path"] for c in h.studio.api_calls()]
    assert paths.index(f"/api/worker/jobs/{JOB_A}/fail") < paths.index("/api/worker/claim")
    ledger = h.ledger()
    assert ledger.committed("2026-12-11") == 50
    assert ledger.days["2026-12-12"]["spent"][JOB_A] == 0.0


# ---------------------------------------------------------------------------
# 8d. Pipelines never outlive the worker, and are never run twice
# ---------------------------------------------------------------------------

SUB_WORKER = r'''
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from src.web_worker import process
child = process.start([sys.executable, sys.argv[2], sys.argv[3]])
Path(sys.argv[4]).write_text(str(child.pid), encoding="utf-8")
time.sleep(120)
'''

PIPELINE_WITH_GRANDCHILD = r'''
import subprocess, sys, time
from pathlib import Path
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path(sys.argv[1]).write_text(str(grandchild.pid), encoding="utf-8")
time.sleep(60)
'''


def _read_pid(path: Path, process: subprocess.Popen, seconds: float = 30) -> int:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            return int(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            assert process.poll() is None, process.stderr.read().decode("utf-8", "replace")
            time.sleep(0.1)
    raise AssertionError(f"{path.name} never appeared")


@pytest.mark.skipif(os.name != "nt", reason="Job Objects are Windows-only")
def test_a_hard_kill_of_the_worker_takes_the_pipeline_tree_with_it(tmp_path):
    sub, pipeline = tmp_path / "sub_worker.py", tmp_path / "pipeline.py"
    sub.write_text(SUB_WORKER, encoding="utf-8")
    pipeline.write_text(PIPELINE_WITH_GRANDCHILD, encoding="utf-8")
    child_file, grandchild_file = tmp_path / "child.pid", tmp_path / "grandchild.pid"
    repo = Path(__file__).resolve().parents[1]
    worker = subprocess.Popen([sys.executable, str(sub), str(repo), str(pipeline), str(grandchild_file),
                               str(child_file)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE)
    pids: list[int] = []
    try:
        pids = [_read_pid(child_file, worker), _read_pid(grandchild_file, worker)]
        assert all(_alive(pid) for pid in pids)
        worker.kill()  # TerminateProcess: no cleanup code runs in the worker
        worker.wait(timeout=10)
        deadline = time.monotonic() + 5
        while any(_alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not any(_alive(pid) for pid in pids)
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.stderr.close()
        for pid in pids:
            if _alive(pid):
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


@pytest.mark.skipif(os.name != "nt", reason="reads command lines with PowerShell")
def test_recovery_stops_a_leftover_pipeline_but_never_an_unrelated_pid(h):
    sleeper = "import time; time.sleep(60)"
    leftover = subprocess.Popen([sys.executable, "-c", sleeper, "resume", str(h.job_dir(JOB_A) / "runs")])
    unrelated = subprocess.Popen([sys.executable, "-c", sleeper, "something-else"])
    try:
        for job_id, pid in ((JOB_A, leftover.pid), (JOB_B, unrelated.pid)):
            run_dir = h.job_dir(job_id) / "runs" / "input" / "2026-12-11T05-00-00Z"
            run_dir.mkdir(parents=True)
            (run_dir / "run.json").write_text("{}", encoding="utf-8")
            (h.job_dir(job_id) / "state.json").write_text(json.dumps({
                "jobId": job_id, "runDir": str(run_dir), "command": [], "pid": pid,
                "startedAt": "2026-12-11T05:00:00Z"}), encoding="utf-8")
            h.studio.running(make_job(job_id))
        h.seed_ledger({"2026-12-11": {"reserved": {JOB_A: 30.0, JOB_B: 30.0}, "spent": {}}})
        h.control(exit=1, lines=["Message:      stop here"])
        h.worker.recover()
        assert leftover.poll() is not None  # its command line names A: stopped before the resume
        assert unrelated.poll() is None  # a reused pid whose command line doesn't name B: untouched
        assert len(h.studio.api_calls("/fail")) == 2  # both were resumed
        log = h.worker_log()
        assert f"{JOB_A}: stopped its pipeline (pid {leftover.pid})" in log
        assert log.index(f"{JOB_A}: stopped its pipeline") < log.index(f"{JOB_A}: resuming")
        assert f"{JOB_B}: stopped" not in log
    finally:
        for child in (leftover, unrelated):
            if child.poll() is None:
                child.kill()
            child.wait(timeout=10)


# ---------------------------------------------------------------------------
# 9. Retry
# ---------------------------------------------------------------------------

def test_5xx_and_network_errors_are_retried(h):
    h.studio.faults[("POST", "/api/worker/heartbeat")] = [503, "network", 500]
    pauses = []
    api = StudioApi(API, TOKEN, transport=httpx.MockTransport(h.studio.handler), sleep=pauses.append)
    api.heartbeat({"state": "idle"})
    assert len(h.studio.api_calls("/heartbeat")) == 4
    assert pauses == [2.0, 4.0, 8.0]
    h.studio.faults[("POST", "/api/worker/heartbeat")] = [503, 503, 503, 503]
    with pytest.raises(ApiError) as caught:
        api.heartbeat({"state": "idle"})
    assert caught.value.status == 503 and len(h.studio.api_calls("/heartbeat")) == 8
    api.close()


def test_4xx_is_not_retried(h):
    h.studio.faults[("POST", "/api/worker/heartbeat")] = [400]
    api = StudioApi(API, TOKEN, transport=httpx.MockTransport(h.studio.handler), sleep=lambda _s: None)
    with pytest.raises(ApiError) as caught:
        api.heartbeat({"state": "idle"})
    assert caught.value.status == 400 and "Injected failure." in str(caught.value)
    assert len(h.studio.api_calls("/heartbeat")) == 1
    bad = StudioApi(API, "wrong-token", transport=httpx.MockTransport(h.studio.handler), sleep=lambda _s: None)
    with pytest.raises(ApiError) as caught:
        bad.claim({}, 60)
    assert caught.value.status == 401 and len(h.studio.api_calls("/claim")) == 1
    api.close()
    bad.close()


# ---------------------------------------------------------------------------
# 10. Secrets stay out of logs and out of what the site is sent
# ---------------------------------------------------------------------------

SECRETS = (TOKEN, KEY_VALUE, "PRESIGNED_query_secret_42")


def _assert_clean(*texts: str) -> None:
    for text in texts:
        for secret in SECRETS:
            assert secret not in text


@needs_ffmpeg
def test_secrets_stay_out_when_a_presigned_upload_fails(h, capsys):
    h.control(events=HAPPY_EVENTS, video="good")
    h.studio.queue(make_job(JOB_A))
    h.studio.faults[("PUT", f"/jobs/{JOB_A}/video.mp4")] = ["network", 500, "network", 502]
    h.worker.run(once=True)
    fail = h.studio.api_calls("/fail")
    assert len(fail) == 1 and fail[0]["body"] == {"costUsd": 0.8, "error": "The video could not be uploaded."}
    assert len(h.studio.blob_calls("PUT")) == 4
    log = h.worker_log()
    out = capsys.readouterr().out
    assert "PUT to blob.example" in log and "PUT to blob.example" in out
    _assert_clean(log, out, json.dumps([c["body"] for c in h.studio.api_calls()]))


def test_secrets_are_scrubbed_from_the_failure_sent_to_the_site(h, capsys):
    leaky = f"Message: provider refused key {KEY_VALUE} at https://{BLOB_HOST}/x?{QUERY} token {TOKEN}"
    h.control(exit=1, lines=[leaky])
    h.studio.queue(make_job(JOB_A))
    h.studio.faults[("GET", f"/jobs/{JOB_A}/input.pdf")] = ["network"]  # retried, then fine
    h.worker.run(once=True)
    error = h.studio.api_calls("/fail")[0]["body"]["error"]
    assert error == f"provider refused key [redacted] at {BLOB_HOST} token [redacted]"
    # The presigned query string was remembered as a secret.
    assert any("PRESIGNED_query_secret_42" in value for value in h.worker.secret_values)
    log = h.worker_log()
    out = capsys.readouterr().out
    assert "GET from blob.example: network error (ConnectError); retrying" in log
    _assert_clean(log, out, json.dumps([c["body"] for c in h.studio.api_calls()]))
    # A log line that quotes a presigned URL keeps only the host.
    setup_logging(h.work, lambda: h.worker.secret_values)
    from src.web_worker.worker import log as worker_log

    worker_log.info("odd: %s and %s", f"https://{BLOB_HOST}/jobs/x?{QUERY}", QUERY)
    _assert_clean(h.worker_log(), capsys.readouterr().out)


def test_config_reads_worker_env_and_keys_env(tmp_path, monkeypatch):
    from src.web_worker.config import ConfigError, load_config, subprocess_env

    monkeypatch.delenv("KEYS_ENV", raising=False)
    (tmp_path / "keys.env").write_text(f"GEMINI_API_KEY={KEY_VALUE}\n", encoding="utf-8")
    env_file = tmp_path / "worker.env"
    env_file.write_text(f"STUDIO_URL=https://studio.example/\nWORKER_TOKEN={TOKEN}\n"
                        f"WORK_DIR={tmp_path / 'jobs'}\nDAILY_CAP_USD=50\n", encoding="utf-8")
    config = load_config(env_file)
    assert config.studio_url == "https://studio.example" and config.token == TOKEN
    assert config.work_dir == tmp_path / "jobs" and config.daily_cap_usd == 50
    assert config.max_job_budget_usd == 30 and config.keys_env == tmp_path / "keys.env"
    assert set(config.secrets()) == {TOKEN, KEY_VALUE}
    monkeypatch.setenv("WORKER_TOKEN", TOKEN)
    env = subprocess_env(config)
    assert env["GEMINI_API_KEY"] == KEY_VALUE and "WORKER_TOKEN" not in env
    env_file.write_text("STUDIO_URL=http://studio.example\nWORKER_TOKEN=x\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="https"):
        load_config(env_file)
    env_file.write_text("STUDIO_URL=https://studio.example\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="WORKER_TOKEN"):
        load_config(env_file)


def test_help_lists_once_and_config():
    result = subprocess.run([sys.executable, "-m", "src.web_worker", "--help"],
                            capture_output=True, text=True, timeout=60,
                            cwd=Path(__file__).resolve().parents[1])
    assert result.returncode == 0 and "--once" in result.stdout and "--config" in result.stdout
