"""Compile a ShotSpec into per-frame tracks for Blender and an overlay plan.

All timing and motion is decided here, in plain Python, so it is testable
without Blender. Manoeuvres come from the prop's catalogue entry: rotor speed
deltas (thrust follows T = k w^2), control-surface deflections, and an eased
attitude and drift response that lags the control input slightly. Motion is
bounded so the craft stays in frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .blender import catalog
from .spec import (AttitudeEvent, AxesEvent, CalloutEvent, CameraEvent, CaptionEvent, EquationEvent,
                   ExplodeEvent, HighlightEvent, JointEvent, ManeuverEvent, ShotSpec,
                   TitleEvent, XrayEvent)

RAMP = 0.5            # seconds for eased state changes
CAMERA_MOVE = 1.6     # seconds for a camera change
VISUAL_SPIN = 26.0    # rad/s of on-screen rotor rotation at base speed (< 90 deg/frame)
HOVER_ARROW = 0.32    # thrust arrow length at base speed
ROTOR_DELTA = 0.25    # rotor speed change at manoeuvre magnitude 1
RESPONSE_LAG = 0.25   # seconds the attitude trails the control input
BOB = 0.012           # metres of idle bob while rotors turn
CALLOUT_ROOM = 0.25   # extra camera distance (fraction) while callouts are up
EXPLODE_ROOM = 0.32   # extra camera distance (fraction) at full explode
AXES_ROOM = 0.15      # extra camera distance (fraction) while the world axes are up
EXPLODE_LIFT = 0.45   # metres the craft rises at full explode, clear of the floor
FRAMING = 4.2         # hero camera distance per unit of prop radius
FOCUS = 1.8           # camera distance per unit of prop radius when focused on a part

VIEWS = {  # azimuth from +x (deg), elevation (deg), distance factor
    "hero": (-48.0, 21.0, 1.0),
    "front": (0.0, 16.0, 0.95),
    "side": (-90.0, 14.0, 0.97),
    "top": (-90.0, 82.0, 1.4),
    "rear_quarter": (-138.0, 22.0, 0.95),
    "low": (-38.0, -3.0, 0.92),
    "high": (-58.0, 38.0, 1.0),   # three-quarter from above: explodes, planforms
}


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def envelope(t: float, start: float, end: float, ramp: float = RAMP) -> float:
    """1 inside [start, end] with eased ramps of ``ramp`` seconds at both ends."""
    if t <= start or t >= end:
        return 0.0
    r = min(ramp, (end - start) / 2.0)
    if r <= 0:
        return 1.0
    return smoothstep((t - start) / r) * smoothstep((end - t) / r)


def merge_windows(windows: list[tuple[float, float]], gap: float = 0.05) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def frd_to_blender(vector) -> tuple[float, float, float]:
    x, y, z = vector
    return (x, -y, -z)


@dataclass
class CompiledShot:
    blender: dict
    overlay: dict
    anchors: list[str] = field(default_factory=list)


def _camera_pose(spec: ShotSpec, view: str, zoom: float, focus: str | None):
    az, el, factor = VIEWS[view]
    az = catalog.CATALOG[spec.prop].get("azimuths", {}).get(view, az)
    radius = catalog.CATALOG[spec.prop]["radius"]
    offset = (0.0, 0.0, 0.0)
    dist = FRAMING * radius * factor
    if focus:
        offset = tuple(catalog.prop_parts(spec.prop)[focus]["anchor"])
        dist = FOCUS * radius
    return az, el, dist / zoom, offset


def _camera_tracks(spec: ShotSpec, times: list[float], body_pos: list[tuple]) -> dict:
    events = sorted((e for e in spec.events if isinstance(e, CameraEvent)), key=lambda e: e.start)
    az, el, dist, offset = _camera_pose(spec, "hero", 1.0, None)
    current = (az, el, dist, offset)
    plan: list[tuple[CameraEvent, tuple, tuple]] = []
    for event in events:
        target = _camera_pose(spec, event.view, event.zoom, event.focus)
        delta = (target[0] - current[0] + 180.0) % 360.0 - 180.0  # shortest way round
        target = (current[0] + delta, *target[1:])
        plan.append((event, current, target))
        current = (target[0] + event.orbit_degrees, target[1], target[2], target[3])

    callouts = [e for e in spec.events if isinstance(e, CalloutEvent)]
    explodes = [e for e in spec.events if isinstance(e, ExplodeEvent)]
    world_axes = [e for e in spec.events if isinstance(e, AxesEvent) and e.frame == "world"]
    # Aim at the middle of the exploded stack, not the hub: parts fly further up
    # (GPS mast) than down (landing gear), so the hub sits low in the spread.
    lifts = [part["explode"][2] for part in catalog.prop_parts(spec.prop).values()]
    explode_centre = (max(lifts + [0.0]) + min(lifts + [0.0])) / 2.0
    out = {k: [] for k in ("x", "y", "z", "tx", "ty", "tz", "lens")}
    for t, pos in zip(times, body_pos):
        room = 1.0 + CALLOUT_ROOM * max([envelope(t, e.start - 0.3, e.end, 0.9) for e in callouts]
                                        or [0.0])
        exploded = max([e.amount * envelope(t, e.start, e.end, 1.4) for e in explodes] or [0.0])
        room += EXPLODE_ROOM * exploded
        room += AXES_ROOM * max([envelope(t, e.start - 0.3, e.end, 0.9) for e in world_axes]
                                or [0.0])
        pose = (az, el, dist, offset)
        for event, before, after in plan:
            if t < event.start:
                break
            move = min(CAMERA_MOVE, max(0.3, (event.end - event.start) * 0.5))
            k = smoothstep((t - event.start) / move)
            span = max(event.end - event.start, 1e-6)
            orbit = event.orbit_degrees * smoothstep((t - event.start) / span)
            pose = (
                before[0] + (after[0] - before[0]) * k + orbit,
                before[1] + (after[1] - before[1]) * k,
                before[2] + (after[2] - before[2]) * k,
                tuple(b + (a - b) * k for a, b in zip(after[3], before[3])),
            )
        p_az, p_el, p_dist, p_off = pose
        p_dist *= room
        tx, ty, tz = (pos[0] + p_off[0], pos[1] + p_off[1],
                      pos[2] + p_off[2] - 0.05 + explode_centre * exploded)
        a, e = math.radians(p_az), math.radians(p_el)
        out["x"].append(tx + p_dist * math.cos(e) * math.cos(a))
        out["y"].append(ty + p_dist * math.cos(e) * math.sin(a))
        out["z"].append(tz + p_dist * math.sin(e))
        out["tx"].append(tx)
        out["ty"].append(ty)
        out["tz"].append(tz)
        out["lens"].append(50.0)
    return out


def compile_shot(spec: ShotSpec, *, width: int = 1920, height: int = 1080,
                 samples: int = 16) -> CompiledShot:
    fps = spec.fps
    frames = spec.frame_count()
    times = [i / fps for i in range(frames)]
    dt = 1.0 / fps
    entry = catalog.CATALOG[spec.prop]
    parts = catalog.prop_parts(spec.prop)
    rotors = catalog.prop_rotors(spec.prop)
    joints = catalog.prop_joints(spec.prop)
    manoeuvre_table = catalog.prop_manoeuvres(spec.prop)
    events = spec.events
    tracks: dict[str, dict[str, list[float]]] = {}

    maneuvers = [e for e in events if isinstance(e, ManeuverEvent)]
    joint_events = [e for e in events if isinstance(e, JointEvent)]

    def strength(event: ManeuverEvent) -> float:
        return event.magnitude * (1.0 if event.direction == "positive" else -1.0)

    # control surfaces
    joint_tracks = {name: [0.0] * frames for name in joints}
    active_parts: dict[str, list[float]] = {}
    for f, t in enumerate(times):
        for event in maneuvers:
            k = envelope(t, event.start, event.end, 0.45)
            if k <= 0:
                continue
            for name, share in manoeuvre_table[event.kind].get("joints", {}).items():
                joint_tracks[name][f] += share * joints[name]["limit"] * strength(event) * k
                glow = active_parts.setdefault(joints[name]["part"], [0.0] * frames)
                glow[f] = max(glow[f], 0.85 * k)
        for event in joint_events:
            k = envelope(t, event.start, event.end, 0.45)
            if k <= 0:
                continue
            joint_tracks[event.joint][f] += event.angle * k
            glow = active_parts.setdefault(joints[event.joint]["part"], [0.0] * frames)
            glow[f] = max(glow[f], 0.85 * k)
    for name, values in joint_tracks.items():
        limit = joints[name]["limit"]
        if any(abs(v) > 1e-9 for v in values):
            tracks[f"joint:{name}"] = {"angle": [math.radians(max(-limit, min(limit, v)))
                                                 for v in values]}

    # parts: explode, x-ray fade, highlight
    explodes = [e for e in events if isinstance(e, ExplodeEvent)]
    xrays = [e for e in events if isinstance(e, XrayEvent)]
    highlights = [e for e in events if isinstance(e, HighlightEvent)]
    explode_track = [max([e.amount * envelope(t, e.start, e.end, 1.4) for e in explodes] or [0.0])
                     for t in times]
    for name, info in parts.items():
        channels: dict[str, list[float]] = {}
        if any(abs(c) > 1e-9 for c in info["explode"]) and explodes:
            channels["explode"] = explode_track
        fades = [e for e in xrays if name in (e.parts or entry["default_xray"])]
        if fades:
            channels["alpha"] = [1.0 - max((1.0 - e.opacity) * envelope(t, e.start, e.end, 0.8)
                                           for e in fades) for t in times]
        lit = [e for e in highlights if name in e.parts]
        glow = active_parts.get(name)
        if lit or glow:
            channels["highlight"] = [
                max([envelope(t, e.start, e.end, 0.35) for e in lit]
                    + [glow[f] if glow else 0.0])
                for f, t in enumerate(times)]
        if channels:
            tracks[f"part:{name}"] = channels

    # axes
    for frame in ("body", "world"):
        windows = [e for e in events if isinstance(e, AxesEvent) and e.frame == frame]
        if windows:
            tracks[f"axes:{frame}"] = {"scale": [max(envelope(t, e.start, e.end, 0.6)
                                                     for e in windows) for t in times]}

    # rotors, attitude and drift
    spinning = merge_windows([(e.start, e.end) for e in maneuvers])
    roll, pitch, yaw = [0.0] * frames, [0.0] * frames, [0.0] * frames
    drift = [[0.0, 0.0, 0.0] for _ in range(frames)]
    speeds = {i: [0.0] * frames for i in rotors}
    arrows = [0.0] * frames
    for f, t in enumerate(times):
        base = max([envelope(t, s, e, 0.8) for s, e in spinning] or [0.0])
        delta = {i: 0.0 for i in rotors}
        for event in maneuvers:
            row = manoeuvre_table[event.kind]
            k = envelope(t, event.start, event.end, 0.7)
            lagged = envelope(t, event.start + RESPONSE_LAG, event.end + RESPONSE_LAG, 0.8)
            for i, share in row.get("rotors", {}).items():
                delta[i] += share * ROTOR_DELTA * strength(event) * k
            r, p, y = row.get("attitude", (0, 0, 0))
            roll[f] += r * strength(event) * lagged
            pitch[f] += p * strength(event) * lagged
            if not row.get("hold_heading"):
                yaw[f] += y * strength(event) * lagged
            for axis, amount in enumerate(row.get("drift", (0, 0, 0))):
                drift[f][axis] += amount * strength(event) * lagged
            if event.thrust_arrows and k > 0:
                arrows[f] = max(arrows[f], k)
        for i in rotors:
            speeds[i][f] = base * (1.0 + delta[i])
        drift[f][2] -= BOB * base * math.sin(2 * math.pi * 0.5 * t)  # FRD z is down
    for event in maneuvers:
        row = manoeuvre_table[event.kind]
        if not row.get("hold_heading"):
            continue
        rates = [envelope(t, event.start + RESPONSE_LAG, event.end, 0.7) for t in times]
        total = sum(rates) or 1.0
        turn = row.get("attitude", (0, 0, 0))[2] * strength(event)
        heading = 0.0
        for f in range(frames):
            heading += rates[f] / total
            yaw[f] += turn * heading
    for event in (e for e in events if isinstance(e, AttitudeEvent)):
        for f, t in enumerate(times):
            k = envelope(t, event.start, event.end, 0.6)
            if k <= 0:
                continue
            if event.sequence == "yaw_pitch_roll":
                third = (event.end - event.start) / 3.0
                ramp = max(third * 0.8, 1e-6)
                out = smoothstep((event.end - t) / 0.6)
                yaw[f] += event.yaw * smoothstep((t - event.start) / ramp) * out
                pitch[f] += event.pitch * smoothstep((t - event.start - third) / ramp) * out
                roll[f] += event.roll * smoothstep((t - event.start - 2 * third) / ramp) * out
            else:
                yaw[f] += event.yaw * k
                pitch[f] += event.pitch * k
                roll[f] += event.roll * k

    hover_z = entry["hover_z"]
    position = [tuple(a + b for a, b in zip((0.0, 0.0, hover_z + EXPLODE_LIFT * lift),
                                            frd_to_blender(d)))
                for d, lift in zip(drift, explode_track)]
    tracks["body"] = {
        "x": [p[0] for p in position], "y": [p[1] for p in position],
        "z": [p[2] for p in position],
        "roll": [math.radians(v) for v in roll],
        "pitch": [math.radians(v) for v in pitch],
        "yaw": [math.radians(v) for v in yaw],
    }
    for i, rotor in rotors.items():
        angle, angles = catalog.REST_ANGLE * i, []
        for f in range(frames):
            angles.append(angle)
            angle += rotor["sign"] * VISUAL_SPIN * speeds[i][f] * dt
        tracks[f"rotor:{i}"] = {"angle": angles,
                                "disc": [min(1.0, s) for s in speeds[i]]}
        tracks[f"thrust:{i}"] = {"length": [HOVER_ARROW * (s ** 2) * a
                                            for s, a in zip(speeds[i], arrows)]}

    tracks["camera"] = _camera_tracks(spec, times, position)

    callouts = [e for e in events if isinstance(e, CalloutEvent)]
    anchors = sorted({p for e in callouts for p in e.parts})
    overlay = {
        "fps": fps, "frames": frames, "width": width, "height": height,
        "callouts": [{"start": e.start, "end": e.end, "parts": e.parts,
                      "labels": {p: e.labels.get(p, parts[p]["label"]) for p in e.parts}}
                     for e in callouts],
        "captions": [{"start": e.start, "end": e.end, "text": e.text}
                     for e in events if isinstance(e, CaptionEvent)],
        "titles": [{"start": e.start, "end": e.end, "text": e.text}
                   for e in events if isinstance(e, TitleEvent)],
        "equations": [{"start": e.start, "end": e.end, "latex": e.latex}
                      for e in events if isinstance(e, EquationEvent)],
    }
    blender = {"prop": spec.prop, "width": width, "height": height, "fps": fps,
               "frames": frames, "samples": samples, "motion_blur": True,
               "anchors": anchors, "tracks": tracks}
    return CompiledShot(blender=blender, overlay=overlay, anchors=anchors)
