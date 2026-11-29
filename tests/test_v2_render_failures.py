"""A scene that will not render is repaired, redesigned or shown as its preview, not a static page.

Both static pages in the Hydrograph lecture came from here: a scene whose
code was fixed, then timed out, was given up on after one repair, and a
scene whose full-quality render was killed was never rendered again.
Hermetic: the renderer and the code model are faked.
"""

import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

from src.pipeline_v2 import PipelineV2, PipelineV2Config
from src.pipeline_v2 import pipeline as pipeline_module
from src.pipeline_v2.generation import RENDER_FAILURE_PREFIX, clean_code, generation_request
from src.pipeline_v2.models import VerificationFinding, VisualContractBatch
from src.pipeline_v2.rendering import RenderOutcome
from tests.test_v2_visual_qa import FIXTURE, SCENE, Generator, _code, _scene, _take


def _failed(code: str, message: str, *, safe: bool = True) -> RenderOutcome:
    return RenderOutcome(
        safe=safe, render_success=False, error=message,
        findings=[VerificationFinding(code=code, severity="error", message=message)],
    )


class Renderer:
    """Previews fail for the takes in ``broken``; full renders follow ``full``."""

    def __init__(self, folder: Path, broken: dict[int, RenderOutcome], full=()):
        self.folder, self.broken, self.full = folder, broken, list(full)
        self.calls: list[tuple[str, int]] = []

    def render(self, code, *_args, quality="low", **_kwargs):
        take = _take(code)
        self.calls.append((quality, take))
        if quality == "low" and take in self.broken:
            return self.broken[take]
        if quality != "low" and self.full:
            failure = self.full.pop(0)
            if failure is not None:
                return failure
        video = self.folder / f"{quality}-{take}-{len(self.calls)}.mp4"
        video.write_bytes(b"video")
        return RenderOutcome(safe=True, render_success=True, video_path=str(video), duration_seconds=3.0)

    def terminate_all(self):
        return None


def _run(tmp_path, monkeypatch, renderer, **config):
    async def no_defects(*_args, **_kwargs):
        return []

    monkeypatch.setattr(pipeline_module, "review_frames", no_defects)
    source, lesson, narrated, contract = _scene()
    events: list[tuple[str, dict]] = []

    class Artifacts:
        def write_json(self, path, payload):
            target = tmp_path / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, default=str), encoding="utf-8")

        def event(self, name, **fields):
            events.append((name, fields))

    async def execute(_task_id, _stage, _scene_id, _inputs, operation, **_kwargs):
        value = operation()
        return await value if inspect.isawaitable(value) else value

    async def exercise():
        pipeline = PipelineV2(PipelineV2Config(**{"max_repairs_per_scene": 3, **config}))
        pipeline.renderer = renderer
        pipeline.artifacts = Artifacts()
        pipeline._task = execute
        generator = Generator()
        timed = asyncio.create_task(asyncio.sleep(0, result=narrated.model_dump(mode="json")))
        contracts = asyncio.create_task(asyncio.sleep(
            0, result=VisualContractBatch(contracts=[contract]).model_dump(mode="json"),
        ))
        result = await pipeline._process_scene(
            input_path=FIXTURE, source=source, lesson=lesson, original_scene=narrated,
            timed_scene_task=timed, contract_task=contracts, scene_dir=tmp_path / SCENE,
            generator=generator,
        )
        return result, generator

    result, generator = asyncio.run(exercise())
    return SimpleNamespace(result=result, generator=generator, events=events,
                           names=[name for name, _ in events])


SYNTAX = _failed("SYNTAX_ERROR", "invalid syntax", safe=False)
TIMEOUT = _failed("RENDER_TIMEOUT", "Manim render timed out after 240s. Slowest: Animation 14 at 2.17 s per frame.")
KILLED = _failed("MANIM_RENDER_FAILED", "Manim exited with 3221225786")


# ── a scene that does not render ─────────────────────────────────────────

def test_repairs_go_on_while_the_scene_still_does_not_render(tmp_path, monkeypatch):
    renderer = Renderer(tmp_path, {0: SYNTAX, 1: TIMEOUT})
    run = _run(tmp_path, monkeypatch, renderer)

    # The second repair is told about the timeout, not the old syntax error.
    assert [repair["codes"] for repair in run.generator.repairs] == [["SYNTAX_ERROR"], ["RENDER_TIMEOUT"]]
    assert "repair_continued" in run.names and "repair_rejected" not in run.names
    assert _take(Path(run.result.final_code_path).read_text(encoding="utf-8")) == 2
    assert run.result.status == "REPAIRED_ACCEPTED" and not run.result.fallback_used


def test_a_scene_no_repair_makes_render_gets_a_fresh_design(tmp_path, monkeypatch):
    renderer = Renderer(tmp_path, {0: SYNTAX, 1: TIMEOUT})
    run = _run(tmp_path, monkeypatch, renderer, max_repairs_per_scene=1)

    (_, avoid) = run.generator.avoid
    assert avoid == [RENDER_FAILURE_PREFIX + TIMEOUT.findings[0].message]
    assert "redesign_accepted" in run.names
    assert _take(Path(run.result.final_code_path).read_text(encoding="utf-8")) == 10
    assert run.result.status == "REPAIRED_ACCEPTED" and not run.result.fallback_used


def test_a_render_failure_redesign_asks_for_a_simpler_scene():
    _source, lesson, narrated, contract = _scene()
    _system, prompt = generation_request(
        scene=narrated, contract=contract, source_facts=[], class_name="V2Scene",
        lesson_scene=lesson.scenes[0], avoid_defects=[RENDER_FAILURE_PREFIX + "timed out"],
    )
    payload = json.loads(prompt)
    assert "never rendered" in payload["regeneration_instruction"]
    assert payload["avoid_defects"] == [RENDER_FAILURE_PREFIX + "timed out"]


# ── a full-quality render that fails ─────────────────────────────────────

def test_a_failed_full_render_is_rendered_once_more(tmp_path, monkeypatch):
    renderer = Renderer(tmp_path, {}, full=[KILLED, None])
    run = _run(tmp_path, monkeypatch, renderer)

    assert "high_render_retry" in run.names
    assert [call for call in renderer.calls if call[0] != "low"] == [("medium", 0), ("medium", 0)]
    assert run.result.render_video_path.endswith("medium-0-3.mp4")
    assert run.result.status == "ACCEPTED" and not run.result.fallback_used


def test_a_full_render_that_keeps_failing_shows_the_preview_not_a_page(tmp_path, monkeypatch):
    renderer = Renderer(tmp_path, {}, full=[KILLED, KILLED])
    run = _run(tmp_path, monkeypatch, renderer)

    assert "high_render_preview_used" in run.names
    assert Path(run.result.render_video_path).name == "low-0-1.mp4"
    assert run.result.status == pipeline_module.PREVIEW_RENDER_STATUS
    assert not run.result.fallback_used


def test_a_full_render_that_timed_out_is_not_rendered_again(tmp_path, monkeypatch):
    renderer = Renderer(tmp_path, {}, full=[TIMEOUT])
    run = _run(tmp_path, monkeypatch, renderer)

    assert "high_render_retry" not in run.names
    assert run.result.status == pipeline_module.PREVIEW_RENDER_STATUS


# ── the code in a model reply ────────────────────────────────────────────

SCENE_CODE = _code(3).rstrip("\n")


def test_prose_after_the_code_is_dropped():
    reply = (
        SCENE_CODE + "\n        \n\nLooking closely at the animation flow and requirements:\n"
        "- Single `Scene` subclass with only `from manim import *`.\n\n"
        "I am ready to output the final executable Python code."
    )
    assert clean_code(reply) == SCENE_CODE + "\n"


def test_a_fenced_block_is_taken_from_a_chatty_reply():
    reply = f"Here is the scene:\n```python\n{SCENE_CODE}\n```\nIt shows the fact."
    assert clean_code(reply) == SCENE_CODE + "\n"
    assert clean_code(f"```python\n{SCENE_CODE}\n```") == SCENE_CODE + "\n"


def test_a_real_syntax_error_in_the_scene_is_never_cut_away():
    broken = SCENE_CODE.replace("self.wait(3)", "self.play(Create(Dot())\n        self.wait(3)")
    reply = broken + "\n\nThat is the whole scene."
    # Nothing after the scene's own error is dropped: the error still shows.
    assert clean_code(reply) == reply + "\n"
