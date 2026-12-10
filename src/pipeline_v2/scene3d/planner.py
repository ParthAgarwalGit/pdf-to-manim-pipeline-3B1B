"""Which scenes become 3D object shots, and the ShotSpec each one plays.

Three steps, all flag-gated by ``object_shots="auto"``:

1. ``pick_scenes``: one model call per lesson reads every scene and names the
   ones whose point is the physical craft (its parts, how its motors or
   control surfaces act, its attitude, its frames), with a prop from the
   catalogue.
2. ``gate_picks``: deterministic. Drops picks whose visual contract is
   equation- or graph-led, that run too long to render, or that pass the
   per-run count and seconds caps, in scene order.
3. ``write_shot_spec``: one model call per kept scene turns the timed
   narration beats into a validated ``ShotSpec``, or answers "unsuitable",
   which sends the scene back to 2D Manim.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from ..model_config import TEXT_MODEL
from ..providers import clean_json_text
from ..state import BudgetExceeded
from .blender import catalog
from .spec import ShotSpec

PICK_PROMPT_VERSION = "object-shot-pick-1"
SHOT_PROMPT_VERSION = "object-shot-spec-1"
SHOT_FPS = 30
# Scenes led by algebra, plots or step tables stay 2D even when they mention the craft.
VETO_ARCHETYPES = {"formula_derivation", "graph_plot", "worked_example", "algorithm_trace",
                   "data_demo"}
MAX_SCENE_SECONDS = 150.0

# What each prop shows and the conventions every caption must respect. These
# are the catalogue's facts (motor numbering, spin, axes, signs); the shot
# writer is told to keep its words consistent with them.
CONVENTIONS = {
    "quadcopter": (
        "An X-layout quadcopter. Motor 1 is front-right and spins counter-clockwise (CCW), "
        "motor 2 rear-right CW, motor 3 rear-left CCW, motor 4 front-left CW (seen from above). "
        "Body axes are FRD: x forward, y right, z down; the world frame is NED. "
        "Manoeuvres and what they show: hover (all four thrusts equal, total thrust = weight); "
        "climb (all four speed up); roll, direction positive = right side down, slows props 1 and 2 "
        "and speeds up 3 and 4, drifts right; pitch, direction negative = nose down, slows props 1 "
        "and 4 and speeds up 2 and 3, moves forward (positive = nose up, the opposite); yaw, "
        "direction positive = nose turns right, speeds up the CCW props 1 and 3 and slows 2 and 4 "
        "(the body turns against the faster props' spin). Thrust arrows scale with rotor speed "
        "squared (T = k omega^2)."
    ),
    "fixed_wing": (
        "A conventional fixed-wing drone with a tractor propeller at the nose, a main wing with "
        "ailerons, a horizontal tail with an elevator and a fin with a rudder. Body axes are FRD: "
        "x forward, y right, z down. Joints (degrees, positive = trailing edge up for ailerons and "
        "elevator, trailing edge right for the rudder): aileron_right, aileron_left, elevator, "
        "rudder. Manoeuvres: cruise (level flight); climb (throttle up and elevator up); roll, "
        "direction positive = right wing down, right aileron up and left aileron down; pitch, "
        "positive = nose up, elevator trailing edge up pushes the tail down; yaw, positive = nose "
        "right, rudder trailing edge right."
    ),
}


def scene3d_version() -> str:
    """Hash of the trusted 3D code and catalogue, for task inputs: a change re-renders."""

    here = Path(__file__).resolve().parent
    files = sorted([*here.glob("*.py"), *(here / "blender").glob("*.py")])
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def prop_brief(prop: str) -> str:
    parts = catalog.prop_parts(prop)
    joints = catalog.prop_joints(prop)
    lines = [CONVENTIONS[prop], "Parts (name: label): " + "; ".join(
        f"{name}: {spec['label']}" for name, spec in parts.items())]
    lines.append("Manoeuvre kinds: " + ", ".join(sorted(catalog.prop_manoeuvres(prop))))
    if joints:
        lines.append("Joints (limit in degrees): " + ", ".join(
            f"{name} ({spec['limit']})" for name, spec in joints.items()))
    return "\n".join(lines)


# ── 1. which scenes ─────────────────────────────────────────────────────


class ScenePick(BaseModel):
    scene_id: str
    prop: Literal["quadcopter", "fixed_wing"]
    why: str = Field(default="", max_length=300)


class ScenePicks(BaseModel):
    picks: list[ScenePick] = Field(default_factory=list)


def pick_prompt(scenes: list[dict[str, Any]]) -> str:
    props = "\n\n".join(f"PROP {name}:\n{prop_brief(name)}" for name in catalog.CATALOG)
    listing = "\n\n".join(
        f"[{scene['scene_id']}] {scene['title']}\nGoal: {scene['goal']}\n"
        f"Narration: {scene['narration'][:900]}"
        for scene in scenes
    )
    return f"""A lecture video is made of scenes. Most are 2D Manim drawings (equations, plots,
diagrams). A few can instead be a lit 3D model of a drone, animated and labelled, when the
scene's point is the physical craft itself.

Pick a scene for 3D only when what the narration explains is best seen on the craft:
- where its parts are and what they are (components, layout, inside the body);
- how its rotors, motors or control surfaces act and what that does to the craft
  (thrust at each rotor, motor mixing for roll, pitch and yaw, aileron, elevator, rudder);
- its attitude and motion in space (roll, pitch, yaw, Euler-angle rotations, hover, climb);
- the body frame against the world frame on the craft.
Do not pick a scene whose point is algebra or a derivation, a matrix, a graph or plot, a block
diagram, a table, history, definitions in words, or a comparison of numbers, even when it
mentions drones. Do not pick a scene about a craft the props below cannot show (a hexacopter,
a helicopter, a VTOL hybrid, a specific commercial model). When in doubt, leave it 2D.
Pick the prop the scene is about; a scene about multirotors gets the quadcopter.

{props}

SCENES:
{listing}

Return JSON {{"picks": [{{"scene_id": "...", "prop": "quadcopter" | "fixed_wing",
"why": "one sentence: what the viewer sees in 3D that a 2D drawing would not show"}}]}}.
An empty list is a good answer when no scene qualifies."""


async def pick_scenes(router: Any, scenes: list[dict[str, Any]], task_id: str) -> list[dict]:
    prompt = pick_prompt(scenes)
    picks = await router.structured(
        stage="object_shots", task_id=task_id, provider="google", model=TEXT_MODEL,
        system="You choose which scenes of an engineering lecture need a 3D model of the aircraft.",
        prompt=prompt, schema=ScenePicks, fallback=ScenePicks, max_output_tokens=3000,
    )
    known = {scene["scene_id"] for scene in scenes}
    seen: set[str] = set()
    kept = []
    for pick in picks.picks:
        if pick.scene_id in known and pick.scene_id not in seen:
            seen.add(pick.scene_id)
            kept.append(pick.model_dump())
    return kept


# ── 2. the gate ─────────────────────────────────────────────────────────


def gate_picks(
    picks: list[dict], order: list[str], durations: dict[str, float],
    archetypes: dict[str, str], *, max_shots: int, max_seconds: float,
) -> tuple[dict[str, dict], list[dict]]:
    """Keep picks in scene order under the caps. Returns (kept by scene id, every decision)."""

    by_scene = {pick["scene_id"]: pick for pick in picks}
    kept: dict[str, dict] = {}
    decisions: list[dict] = []
    total = 0.0
    for scene_id in order:
        pick = by_scene.get(scene_id)
        if pick is None:
            continue
        seconds = float(durations.get(scene_id) or 0.0)
        archetype = archetypes.get(scene_id, "")
        reason = ""
        if archetype in VETO_ARCHETYPES:
            reason = f"its visual contract is {archetype}, which stays 2D"
        elif seconds <= 0.0:
            reason = "its narration has no measured length"
        elif seconds > MAX_SCENE_SECONDS:
            reason = f"{seconds:.0f}s is longer than the {MAX_SCENE_SECONDS:.0f}s a 3D shot may run"
        elif len(kept) >= max_shots:
            reason = f"the run already has {max_shots} 3D scenes"
        elif total + seconds > max_seconds:
            reason = f"it would pass the run's {max_seconds:.0f}s of 3D"
        decision = {**pick, "seconds": round(seconds, 2), "archetype": archetype,
                    "kept": not reason, "reason": reason}
        decisions.append(decision)
        if not reason:
            kept[scene_id] = decision
            total += seconds
    return kept, decisions


# ── 3. the shot ─────────────────────────────────────────────────────────


EVENT_GUIDE = """Events (times in seconds on the scene clock; "start" and "end" on every event):
- {"action": "camera", "view": "hero"|"front"|"side"|"top"|"rear_quarter"|"low"|"high",
   "zoom": 0.5-3 (1 = whole craft), "orbit_degrees": -180..180 (slow orbit over the window),
   "focus": optional part name to frame closely}. The camera holds its last pose until the next
   camera event. hero = three-quarter front; side shows pitch; front shows roll; top shows yaw
   and the motor layout; high = three-quarter from above, best for exploded views.
- {"action": "callout", "parts": [up to 6 part names], "labels": {part: "short label"}}: labels
  with leader lines. Labels default to the catalogue label; override only to add a fact the
  narration says (e.g. "1 · CCW").
- {"action": "highlight", "parts": [...]}: a gold glow on parts.
- {"action": "xray", "parts": [] (empty = the body shell), "opacity": 0.12}: see inside.
- {"action": "explode", "amount": 0-1}: pull the parts apart; only while hovering or cruising.
- {"action": "maneuver", "kind": <manoeuvre kind>, "direction": "positive"|"negative",
   "magnitude": 0-1, "thrust_arrows": true|false}: the craft flies the manoeuvre with its rotors,
   surfaces and attitude moving together.
- {"action": "joint", "joint": <joint>, "angle": degrees}: move one control surface alone.
- {"action": "attitude", "roll": deg, "pitch": deg, "yaw": deg,
   "sequence": "together"|"yaw_pitch_roll"}: rotate the craft; yaw_pitch_roll plays the three
   Euler rotations one after another (yaw, then pitch, then roll).
- {"action": "axes", "frame": "body"|"world"}: show the body (FRD) or world (NED) axes.
- {"action": "caption", "text": "<= 72 characters"}: one line at the bottom.
- {"action": "title", "text": "<= 48 characters"}: top left, only at the very start.
- {"action": "equation", "latex": "one short MathTex line"}: a formula panel at the top right."""


def shot_prompt(prop: str, title: str, goal: str, beats: list[dict], duration: float) -> str:
    beat_lines = "\n".join(
        f"[{beat['start']:.1f}-{beat['end']:.1f}s] {beat['text']}" for beat in beats
    )
    return f"""Direct a 3D animation of a {prop.replace('_', '-')} drone for one scene of a lecture.
The narration below is already recorded; the picture must follow it beat by beat.

THE PROP
{prop_brief(prop)}

THE SCENE: {title}
Goal: {goal}
Length: {duration:.1f} s. Narration beats with their times:
{beat_lines}

{EVENT_GUIDE}

Rules:
- Start with a camera event at 0. Each beat's change starts at, or just after, that beat's
  start, and shows what that beat says. Hold a camera view at least 3 s; at most one camera
  move per beat.
- Show one caption, one callout and one equation at a time; never overlap two of a kind.
  Captions restate the beat's point in plain words; they never add a claim the narration does
  not make.
- Every caption, label and equation must agree with THE PROP's conventions (motor numbers,
  spin directions, axes, signs). If the narration numbers motors differently, describe the
  motors by position ("front-right") instead of by number.
- Equations: short MathTex only, e.g. "T_i = k\\\\omega_i^2" or "\\\\sum_i T_i = mg"; no text
  environments, no aligned blocks.
- Explode only while the craft hovers or cruises, and bring it back together before it moves.
- Use only the part names, manoeuvre kinds and joints listed for THE PROP.
- If this narration is not about something this prop can show (another kind of aircraft, a
  plot, a derivation), do not force it: answer {{"unsuitable": "one sentence why"}}.

Return JSON: {{"events": [...]}} or {{"unsuitable": "..."}}."""


def _clamp(events: list[dict], duration: float) -> list[dict]:
    kept = []
    for event in events:
        if not isinstance(event, dict):
            continue
        try:
            start, end = float(event.get("start", 0.0)), float(event.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if start >= duration - 0.2:
            continue
        kept.append({**event, "start": max(0.0, start), "end": min(end, duration)})
    return kept


async def write_shot_spec(
    router: Any, *, task_id: str, scene_id: str, prop: str, title: str, goal: str,
    beats: list[dict], duration: float, attempts: int = 3,
) -> dict:
    """``{"spec": <ShotSpec JSON>}`` or ``{"unsuitable": reason}``; raises if no valid spec."""

    prompt = shot_prompt(prop, title, goal, beats, duration)
    error = ""
    for attempt in range(attempts):
        asked = prompt if not error else (
            prompt + f"\n\nYour previous answer did not validate: {error}\nReturn a corrected, "
            "complete answer.")
        response = await router.text(
            stage="object_shots", task_id=f"{task_id}-{attempt}", provider="google",
            model=TEXT_MODEL, scene_id=scene_id,
            system="You direct short, exact 3D animations for engineering lectures.",
            prompt=asked, max_output_tokens=12000,
        )
        try:
            data = json.loads(clean_json_text(response.text))
            if not isinstance(data, dict):
                raise ValueError("the answer is not a JSON object")
            if data.get("unsuitable"):
                return {"unsuitable": str(data["unsuitable"])[:300]}
            events = _clamp(list(data.get("events") or []), duration)
            spec = ShotSpec.model_validate({"prop": prop, "duration": round(duration, 3),
                                            "fps": SHOT_FPS, "events": events})
            return {"spec": spec.model_dump(mode="json")}
        except BudgetExceeded:
            raise
        except (ValueError, ValidationError) as exc:
            error = str(exc)[:1500]
    raise ValueError(f"no valid shot after {attempts} attempts: {error}")


def beats_of(scene: Any) -> list[dict]:
    """The timed beats of a NarratedScene as plain dicts for the shot prompt."""

    return [{"start": float(beat.start_seconds), "end": float(beat.end_seconds), "text": beat.text}
            for beat in scene.beats]


def shot_duration(scene: Any) -> Optional[float]:
    seconds = scene.audio_duration_seconds
    return float(seconds) if seconds else None


def resolution(quality: str) -> tuple[int, int]:
    return {"high": (1920, 1080), "medium": (1280, 720)}.get(quality, (854, 480))


def output_fps(quality: str) -> int:
    """Manim's frame rate at ``quality``, so joining scenes needs no re-encode."""

    return {"high": 60, "medium": 30}.get(quality, 15)


def find_blender_path() -> Optional[Path]:
    from .render import find_blender

    return find_blender()


def render_shot_payload(spec: ShotSpec, work_dir: Path, width: int, height: int,
                        fps: int, timeout: float) -> dict:
    """Render ``spec`` and return what the task store keeps: video path, length, timings."""

    from .render import render_object_shot

    shot = render_object_shot(spec, Path(work_dir), width=width, height=height,
                              output_fps=fps, timeout=timeout)
    return {"video": str(shot.video), "duration": shot.duration, "timings": shot.timings}
