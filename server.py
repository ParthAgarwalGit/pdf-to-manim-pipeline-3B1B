"""Grasp Studio — local web app (FastAPI) matching the Vercel site's design.

Serves web/studio.html and provides a real upload -> convert -> live-progress
flow plus a gallery of previously rendered runs. The heavy pipeline runs as a
subprocess (python -m src.cli convert ...); this server never blocks on it and
reports live progress by parsing the run's pipeline.log + counting rendered
scenes on disk.

Run:
    python server.py                # http://localhost:8000
    # (set PORT to change; keys load from keys.env in the subprocess)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
JOBS_DIR = ROOT / "output" / "studio"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

# ---- pre-rendered example runs (served read-only) ----------------------------
# Newest first; the ~13 min attention run is flagged as the latest.
EXAMPLES = [
    {
        "key": "attention",
        "title": "Attention Is All You Need",
        "subtitle": "Transformer architecture, self-attention",
        "minutes": "13 min",
        "latest": True,
        "path": ROOT / "output" / "attention" / "2026-07-07T17-07-54" / "final_with_narration.mp4",
    },
    {
        "key": "svd_half",
        "title": "Singular Value Decomposition",
        "subtitle": "Condensed walkthrough",
        "minutes": "42 min",
        "latest": False,
        "path": ROOT / "output" / "svd_half" / "2026-07-02T17-35-31" / "final_with_narration.mp4",
    },
    {
        "key": "svd",
        "title": "Singular Value Decomposition — full",
        "subtitle": "Complete coverage, every section",
        "minutes": "2h 20m",
        "latest": False,
        "path": ROOT / "output" / "svd" / "2026-04-09T09-33-04" / "final_with_narration.mp4",
    },
]
EXAMPLE_BY_KEY = {e["key"]: e for e in EXAMPLES}

# ---- pipeline stages (order + friendly label + nominal seconds for ETA) -------
STAGES = [
    ("Ingestion", "Ingesting the PDF", 2),
    ("Validation", "Validating the file", 2),
    ("Vision+OCR", "Reading pages — vision & OCR", 90),
    ("DocumentSegmenter", "Segmenting the document", 4),
    ("ScriptArchitect", "Writing the storyboard", 300),
    ("StoryboardReview", "Grading the storyboard", 120),
    ("JSONSanitizer", "Validating storyboard schema", 4),
    ("SceneController", "Generating scene code", 900),
    ("VideoRenderer", "Rendering the animations", 5400),
    ("TTS", "Synthesizing narration", 600),
    ("AudioVideoComposer", "Composing the final video", 300),
    ("FinalVideoReview", "Reviewing rendered frames", 120),
    ("Persistence", "Finalizing", 10),
]
STAGE_NAMES = [s[0] for s in STAGES]
STAGE_LABEL = {s[0]: s[1] for s in STAGES}
NOMINAL = {s[0]: s[2] for s in STAGES}

JOBS: Dict[str, dict] = {}

app = FastAPI(title="Grasp Studio")


# ---- helpers -----------------------------------------------------------------
def _run_dir(job_dir: Path) -> Optional[Path]:
    """The pipeline writes to <job_dir>/<pdfstem>/<timestamp>/. Find it."""
    hits = sorted(job_dir.glob("*/*/pipeline.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0].parent if hits else None


def _events(run_dir: Path) -> list:
    log = run_dir / "pipeline.log"
    out = []
    try:
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return out


def _ts(v: str) -> float:
    try:
        return datetime.fromisoformat(v).timestamp()
    except (ValueError, TypeError):
        return 0.0


def _scene_counts(run_dir: Path):
    """(total, done) best-effort from disk. total = scene code files;
    done = rendered scene videos (manim finals, excluding partial movie files),
    falling back to composed clips."""
    total = len(list(run_dir.glob("scene_scene_*.py"))) or len(list(run_dir.glob("scene_*.py")))
    rendered = [
        p for p in run_dir.glob("media/**/*.mp4") if "partial_movie_files" not in p.as_posix()
    ]
    composed = list(run_dir.glob("composed/scene_*_composed.mp4"))
    done = max(len(rendered), len(composed))
    if total and done > total:
        done = total
    return total, done


def _final_video(run_dir: Path) -> Optional[Path]:
    for name in ("final_with_narration.mp4", "final_output.mp4", "final.mp4"):
        p = run_dir / name
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _status(job: dict) -> dict:
    now = time.time()
    elapsed = now - job["start"]
    st = {
        "state": "starting",
        "stage": None,
        "stage_label": "Starting up…",
        "stage_index": 0,
        "stages_total": len(STAGES),
        "elapsed_sec": int(elapsed),
        "eta_total_sec": None,
        "eta_remaining_sec": None,
        "stage_eta_sec": None,
        "scenes_total": None,
        "scenes_done": None,
        "log_tail": [],
        "video_url": None,
        "error": None,
    }

    run_dir = _run_dir(job["dir"])
    proc = job["proc"]
    finished = proc.poll() is not None

    if run_dir is None:
        if finished and proc.returncode not in (0, None):
            st["state"] = "error"
            st["error"] = "The pipeline exited before starting (check keys.env / logs)."
        return st

    events = _events(run_dir)
    total, done = _scene_counts(run_dir)
    if total:
        st["scenes_total"] = total
        st["scenes_done"] = done

    final = _final_video(run_dir)
    if final is not None:
        st["state"] = "done"
        st["stage_label"] = "Done"
        st["stage_index"] = len(STAGES)
        st["video_url"] = f"/result/{job['id']}"
        st["eta_remaining_sec"] = 0
        st["log_tail"] = _log_tail(events)
        return st

    if any(e.get("event") == "pipeline_error" for e in events):
        st["state"] = "error"
        st["error"] = "The pipeline aborted. See the run's pipeline.log for details."
        st["log_tail"] = _log_tail(events)
        return st
    if finished and proc.returncode not in (0, None):
        st["state"] = "error"
        st["error"] = "The pipeline process stopped unexpectedly."
        st["log_tail"] = _log_tail(events)
        return st

    # current stage = last agent_start not yet completed
    starts = [e for e in events if e.get("event") == "agent_start"]
    cur = starts[-1] if starts else None
    if cur is not None:
        name = cur.get("agent_name", "")
        stage_start = _ts(cur.get("timestamp", "")) or job["start"]
        st["state"] = "running"
        st["stage"] = name
        st["stage_label"] = STAGE_LABEL.get(name, name)
        st["stage_index"] = (STAGE_NAMES.index(name) + 1) if name in STAGE_NAMES else st["stage_index"]

        # refine per-stage nominal by scene count
        nominal = dict(NOMINAL)
        if total:
            nominal["SceneController"] = max(nominal["SceneController"], total * 15)
            nominal["VideoRenderer"] = max(nominal["VideoRenderer"], total * 130)
            nominal["TTS"] = max(nominal["TTS"], total * 12)
            nominal["AudioVideoComposer"] = max(nominal["AudioVideoComposer"], total * 6)

        total_est = sum(nominal.get(s, 5) for s in STAGE_NAMES)
        st["eta_total_sec"] = int(total_est)
        st["eta_remaining_sec"] = int(max(0, total_est - elapsed))

        stage_elapsed = max(0.0, now - stage_start)
        if name == "VideoRenderer" and total and done > 0:
            per = stage_elapsed / done
            st["stage_eta_sec"] = int(max(0, (total - done) * per))
        else:
            st["stage_eta_sec"] = int(max(0, nominal.get(name, 30) - stage_elapsed))

    st["log_tail"] = _log_tail(events)
    return st


def _log_tail(events: list, n: int = 8) -> list:
    lines = []
    for e in events[-n:]:
        ev = e.get("event", "")
        agent = e.get("agent_name", "")
        if ev == "agent_start":
            lines.append(f"▶ {STAGE_LABEL.get(agent, agent)}")
        elif ev == "agent_complete":
            ms = e.get("duration_ms")
            secs = f" ({ms/1000:.0f}s)" if isinstance(ms, (int, float)) else ""
            lines.append(f"✓ {STAGE_LABEL.get(agent, agent)}{secs}")
        elif ev == "agent_failure":
            lines.append(f"↻ retrying {STAGE_LABEL.get(agent, agent)}")
    return lines


# ---- routes ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    html = (WEB / "studio.html").read_text(encoding="utf-8")
    examples = [
        {k: e[k] for k in ("key", "title", "subtitle", "minutes", "latest")} for e in EXAMPLES
    ]
    # Replace the comment AND the `[]` fallback so the result is a valid RHS
    # (`= [ ... ];`), not `= [ ... ] [];` which would index the array to undefined.
    return html.replace("/*__EXAMPLES__*/ []", json.dumps(examples))


@app.get("/favicon.svg")
def favicon():
    return FileResponse(WEB / "favicon.svg", media_type="image/svg+xml")


@app.get("/videos/{key}")
def example_video(key: str):
    e = EXAMPLE_BY_KEY.get(key)
    if not e or not Path(e["path"]).exists():
        raise HTTPException(404, "video not found")
    return FileResponse(e["path"], media_type="video/mp4", filename=f"{key}.mp4")


@app.post("/convert")
async def convert(
    file: UploadFile = File(...),
    depth: str = Form("intermediate"),
    audience: str = Form("undergraduate"),
    quality: str = Form("medium"),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a .pdf file")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = job_dir / "input.pdf"
    pdf_path.write_bytes(await file.read())

    cmd = [
        sys.executable, "-m", "src.cli", "convert", str(pdf_path),
        "--output-dir", str(job_dir),
        "--depth", depth, "--audience", audience, "--quality", quality,
    ]
    out = open(job_dir / "cli.out", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT)
    JOBS[job_id] = {
        "id": job_id, "dir": job_dir, "proc": proc, "start": time.time(),
        "pdf": file.filename, "config": {"depth": depth, "audience": audience, "quality": quality},
    }
    return {"job_id": job_id, "pdf": file.filename}


@app.get("/status/{job_id}")
def status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    return JSONResponse(_status(job))


@app.get("/result/{job_id}")
def result(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")
    run_dir = _run_dir(job["dir"])
    final = _final_video(run_dir) if run_dir else None
    if final is None:
        raise HTTPException(404, "no result yet")
    return FileResponse(final, media_type="video/mp4", filename="grasp_output.mp4")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    print(f"Grasp Studio -> http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
