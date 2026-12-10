"""Follow a run's events.jsonl: phase, scene counts, cost and the run_finished event."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .scrub import for_user

PHASE_BY_STAGE = {
    "ocr": "reading",
    "lesson": "planning", "creative_scaffold": "planning", "shotspec": "planning",
    "narration": "writing", "script_review": "writing", "beat_fix": "writing",
    "tts": "voicing",
    "code_generation": "animating", "preview": "animating", "visual_qa": "animating",
    "vision_repair": "animating",
    "high_render": "rendering", "composition": "rendering",
    "final_review": "finishing",
    # Stage names the pipeline uses that the spec's list names by task id instead:
    # the PDF text extraction, the 3D shot plans (shotspec-* tasks), the Blender
    # renders (render3d-* tasks) and the fallback composition (compose-* tasks).
    "source_extraction": "reading",
    "object_shots": "planning",
    "object_render": "rendering",
    "source_fallback": "rendering",
}
PHASE_BY_PREFIX = (
    ("plan", "planning"), ("hook", "writing"), ("redesign", "animating"),
    ("render3d", "rendering"), ("presenter", "presenter"), ("bridge", "presenter"),
    ("delivery", "finishing"), ("final", "finishing"),
)

PHASE_MESSAGES = {
    "queued": "Waiting in the queue",
    "starting": "Starting the renderer",
    "reading": "Reading the PDF",
    "planning": "Planning the lesson",
    "writing": "Writing the narration",
    "voicing": "Recording the voice-over",
    "animating": "Animating the scenes",
    "rendering": "Rendering the video",
    "presenter": "Filming the presenter clips",
    "finishing": "Final checks",
    "uploading": "Uploading the video",
    "done": "Done",
}


def phase_for_stage(stage: Optional[str]) -> Optional[str]:
    """The site phase for a pipeline stage, or None for a stage the mapping doesn't know."""
    if not isinstance(stage, str) or not stage:
        return None
    if stage in PHASE_BY_STAGE:
        return PHASE_BY_STAGE[stage]
    for prefix, phase in PHASE_BY_PREFIX:
        if stage.startswith(prefix):
            return phase
    return None


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


class ProgressTracker:
    """Reads new complete lines from events.jsonl on each ``poll``, from byte 0 the first time."""

    def __init__(self, events_path: Path, phase: str = "starting"):
        self.path = Path(events_path)
        self.offset = 0
        self.pending = b""
        self.phase = phase
        self.call_cost = 0.0
        self.coded_scenes: set[str] = set()
        self.composed_scenes: set[str] = set()
        self.run_finished: Optional[dict] = None

    def poll(self) -> None:
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self.offset)
                data = handle.read()
        except FileNotFoundError:
            return
        if not data:
            return
        self.offset += len(data)
        lines = (self.pending + data).split(b"\n")
        self.pending = lines.pop()  # an unfinished trailing line waits for the next poll
        for line in lines:
            self._take(line)

    def _take(self, line: bytes) -> None:
        try:
            event = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return
        if not isinstance(event, dict):
            return
        kind, stage, scene = event.get("event"), event.get("stage"), event.get("scene_id")
        if kind == "api_call_finished":
            self.call_cost += _number(event.get("actual_usd"))
        elif kind == "task_started":
            self.phase = phase_for_stage(stage) or self.phase
        elif kind == "run_finished":
            self.run_finished = event
        if stage == "code_generation" and scene:
            self.coded_scenes.add(str(scene))
        if kind == "task_finished" and stage == "composition" and scene:
            self.composed_scenes.add(str(scene))

    @property
    def scenes_total(self) -> Optional[int]:
        return len(self.coded_scenes) or None

    @property
    def scenes_done(self) -> Optional[int]:
        return len(self.composed_scenes) if self.coded_scenes else None

    @property
    def cost(self) -> float:
        """The settled cost: the larger of the summed call costs and run_finished.cost_usd."""
        finished = _number((self.run_finished or {}).get("cost_usd"))
        return round(max(self.call_cost, finished), 6)

    def report(self, secrets=()) -> Optional[dict]:
        """The complete call's report from run_finished; None when the run never finished."""
        event = self.run_finished
        if not event:
            return None
        message = for_user(str(event.get("message") or ""), secrets)
        return {
            "runStatus": str(event.get("status") or "UNKNOWN"),
            "scenesTotal": int(_number(event.get("total_scenes"))),
            "scenesOk": int(_number(event.get("successful_scenes"))),
            "message": message or None,
        }
