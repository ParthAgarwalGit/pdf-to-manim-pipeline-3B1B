"""3D object shots: choosing scenes, the gate, and the shot writer (no Blender, no paid calls)."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.pipeline_v2.models import PipelineV2Config
from src.pipeline_v2.pipeline import PipelineV2
from src.pipeline_v2.providers import ProviderResponse
from src.pipeline_v2.scene3d import planner
from src.pipeline_v2.scene3d.spec import ShotSpec


class _Router:
    """Answers each text call with the next canned reply."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.artifacts = SimpleNamespace(event=lambda *a, **k: None)

    async def text(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        return ProviderResponse(text=reply if isinstance(reply, str) else json.dumps(reply),
                                provider="google", model="m", input_units=1, output_units=1,
                                exact_usage=True, raw={})

    async def structured(self, *, schema, fallback, **kwargs):
        self.calls.append(kwargs)
        return schema.model_validate(self.replies.pop(0))


BEATS = [{"start": 0.0, "end": 4.0, "text": "This is a quadcopter."},
         {"start": 4.0, "end": 9.0, "text": "To roll right it slows the two right props."}]


def _write(router, duration=10.0):
    return asyncio.run(planner.write_shot_spec(
        router, task_id="shotspec-s1", scene_id="s1", prop="quadcopter", title="Roll",
        goal="See roll", beats=BEATS, duration=duration))


def test_gate_keeps_picks_in_scene_order_under_every_cap():
    picks = [{"scene_id": s, "prop": "quadcopter", "why": ""} for s in ("s5", "s1", "s2", "s3", "s4")]
    order = ["s1", "s2", "s3", "s4", "s5"]
    durations = {"s1": 60, "s2": 200, "s3": 50, "s4": 70, "s5": 40}
    archetypes = {"s3": "formula_derivation"}
    kept, decisions = planner.gate_picks(picks, order, durations, archetypes,
                                         max_shots=2, max_seconds=125)
    assert list(kept) == ["s1", "s5"]  # s4 would make 130 s; s5 still fits
    reasons = {d["scene_id"]: d["reason"] for d in decisions}
    assert "longer than" in reasons["s2"]
    assert "formula_derivation" in reasons["s3"]
    assert "125s of 3D" in reasons["s4"]
    assert [d["scene_id"] for d in decisions] == order
    kept, decisions = planner.gate_picks(picks, order, durations, archetypes,
                                         max_shots=1, max_seconds=1000)
    assert list(kept) == ["s1"]
    assert "already has 1" in {d["scene_id"]: d["reason"] for d in decisions}["s4"]


def test_gate_caps_total_seconds():
    picks = [{"scene_id": s, "prop": "fixed_wing", "why": ""} for s in ("a", "b")]
    kept, _ = planner.gate_picks(picks, ["a", "b"], {"a": 100, "b": 100}, {},
                                 max_shots=6, max_seconds=150)
    assert list(kept) == ["a"]


def test_picks_drop_unknown_and_repeated_scenes():
    router = _Router([{"picks": [
        {"scene_id": "s2", "prop": "quadcopter", "why": "rotors"},
        {"scene_id": "s2", "prop": "fixed_wing", "why": "again"},
        {"scene_id": "nope", "prop": "quadcopter", "why": "x"}]}])
    scenes = [{"scene_id": s, "title": s, "goal": "g", "narration": "n"} for s in ("s1", "s2")]
    picks = asyncio.run(planner.pick_scenes(router, scenes, "object-shot-plan"))
    assert picks == [{"scene_id": "s2", "prop": "quadcopter", "why": "rotors"}]
    assert "motor 2 rear-right CW" in router.calls[0]["prompt"]


def test_shot_writer_returns_a_valid_clamped_spec():
    router = _Router([{"events": [
        {"action": "camera", "start": 0, "end": 4, "view": "hero"},
        {"action": "maneuver", "start": 4, "end": 30, "kind": "roll"},
        {"action": "caption", "start": 4.2, "end": 9, "text": "Roll: slow props 1 & 2"},
        {"action": "title", "start": 12, "end": 14, "text": "after the end"}]}])
    out = _write(router)
    spec = ShotSpec.model_validate(out["spec"])
    assert spec.duration == 10.0 and spec.fps == planner.SHOT_FPS
    assert max(e.end for e in spec.events) == 10.0
    assert all(e.action != "title" for e in spec.events)
    assert "[4.0-9.0s] To roll right" in router.calls[0]["prompt"]


def test_shot_writer_retries_once_with_the_validation_error():
    bad = {"events": [{"action": "callout", "start": 0, "end": 3, "parts": ["rotor_9"]}]}
    good = {"events": [{"action": "callout", "start": 0, "end": 3, "parts": ["motor_1"]}]}
    router = _Router([bad, good])
    out = _write(router)
    assert out["spec"]["events"][0]["parts"] == ["motor_1"]
    assert "did not validate" in router.calls[1]["prompt"] and "rotor_9" in router.calls[1]["prompt"]


def test_shot_writer_raises_after_three_bad_answers_and_passes_unsuitable_through():
    with pytest.raises(ValueError, match="no valid shot after 3"):
        _write(_Router(["not json", "still not json", "[]"]))
    assert _write(_Router([{"unsuitable": "a hexacopter"}])) == {"unsuitable": "a hexacopter"}


def test_spec_rejects_layouts_the_overlay_cannot_show():
    base = {"prop": "quadcopter", "duration": 10}
    with pytest.raises(ValidationError, match="captions overlap"):
        ShotSpec.model_validate({**base, "events": [
            {"action": "caption", "start": 0, "end": 4, "text": "a"},
            {"action": "caption", "start": 3, "end": 6, "text": "b"}]})
    with pytest.raises(ValidationError, match="explode only while steady"):
        ShotSpec.model_validate({**base, "events": [
            {"action": "maneuver", "start": 0, "end": 6, "kind": "roll"},
            {"action": "explode", "start": 5, "end": 8}]})
    ok = ShotSpec.model_validate({**base, "events": [
        {"action": "maneuver", "start": 0, "end": 10, "kind": "hover"},
        {"action": "explode", "start": 2, "end": 8},
        {"action": "equation", "start": 1, "end": 5, "latex": r"\sum_i T_i = mg"}]})
    assert ok.events[-1].latex == r"\sum_i T_i = mg"


def test_equations_reach_the_overlay_plan():
    from src.pipeline_v2.scene3d.timeline import compile_shot

    spec = ShotSpec.model_validate({"prop": "quadcopter", "duration": 6, "events": [
        {"action": "equation", "start": 1, "end": 4, "latex": r"T = k\omega^2"}]})
    assert compile_shot(spec).overlay["equations"] == [
        {"start": 1.0, "end": 4.0, "latex": r"T = k\omega^2"}]


def test_object_shots_are_off_by_default_and_change_nothing():
    config = PipelineV2Config()
    assert config.object_shots == "off"
    pipeline = PipelineV2(config)
    assert pipeline._object_shot_picks is None and pipeline._object_shot_gate is None
    assert "object_shots" not in json.dumps(config.model_dump(mode="json")).split("object_shots")[0]


def test_scene3d_version_tracks_the_trusted_code():
    version = planner.scene3d_version()
    assert len(version) == 16 and version == planner.scene3d_version()


def test_resolution_follows_quality():
    assert planner.resolution("high") == (1920, 1080)
    assert planner.resolution("medium") == (1280, 720)
    assert planner.resolution("low") == (854, 480)
    assert planner.output_fps("high") == 60 and planner.output_fps("low") == 15


# Every event and field EVENT_GUIDE tells the shot writer about, with non-default values.
GUIDE_EVENTS = [
    {"action": "camera", "view": "high", "zoom": 1.6, "orbit_degrees": -20, "focus": "motor_1"},
    {"action": "callout", "parts": ["motor_1"], "labels": {"motor_1": "1 · CCW"}},
    {"action": "highlight", "parts": ["motor_2"]},
    {"action": "xray", "parts": ["canopy"], "opacity": 0.3},
    {"action": "explode", "amount": 0.7},
    {"action": "maneuver", "kind": "roll", "direction": "negative", "magnitude": 0.4,
     "thrust_arrows": False},
    {"action": "attitude", "roll": 10, "pitch": -5, "yaw": 30, "sequence": "yaw_pitch_roll"},
    {"action": "axes", "frame": "world"},
    {"action": "caption", "text": "a caption"},
    {"action": "title", "text": "a title"},
    {"action": "equation", "latex": r"T_i = k\omega_i^2"},
]


def test_every_field_the_shot_guide_documents_reaches_the_spec():
    for i, event in enumerate(GUIDE_EVENTS):
        word = event["action"]
        assert f'"action": "{word}"' in planner.EVENT_GUIDE, word
        window = {"start": float(i), "end": i + 0.9}
        # Explode only while steady; nothing else moves at that time.
        dumped = ShotSpec.model_validate({"prop": "quadcopter", "duration": 20,
                                          "events": [{**event, **window}]}).model_dump()["events"][0]
        for field, value in event.items():
            assert field in planner.EVENT_GUIDE, field
            assert dumped[field] == value, (word, field)
    joint = {"action": "joint", "joint": "elevator", "angle": -12, "start": 0, "end": 2}
    dumped = ShotSpec.model_validate({"prop": "fixed_wing", "duration": 5,
                                      "events": [joint]}).model_dump()["events"][0]
    assert dumped["joint"] == "elevator" and dumped["angle"] == -12


def test_spec_rejects_misnamed_fields_and_eaten_latex_backslashes():
    base = {"prop": "quadcopter", "duration": 5}
    with pytest.raises(ValidationError, match="Extra inputs"):
        ShotSpec.model_validate({**base, "events": [
            {"action": "maneuver", "start": 0, "end": 2, "kind": "roll", "dir": "negative"}]})
    for eaten in ("T = k\tau", "\frac{a}{b}", "\theta"):  # what "\tau", "\frac", "\theta" become
        with pytest.raises(ValidationError, match="control character"):
            ShotSpec.model_validate({**base, "events": [
                {"action": "equation", "start": 0, "end": 2, "latex": eaten}]})
    assert "k\\\\omega_i^2" in planner.shot_prompt("quadcopter", "t", "g", BEATS, 9.0)
