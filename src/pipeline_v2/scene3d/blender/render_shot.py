"""Render one 3D object shot from a resolved shot file (runs inside Blender).

    blender -b --factory-startup -P render_shot.py -- shot.json OUT_DIR [--still N]

The shot file is produced and validated by the pipeline. It holds per-frame
tracks for every animated channel, so this script never decides timing: it
builds the prop, keys the tracks, renders transparent PNG frames and writes
``anchors.json`` with each labelled part's screen position per frame.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bpy  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402

import catalog  # noqa: E402
import look  # noqa: E402
import props  # noqa: E402

LINEAR = 1  # Keyframe.interpolation enum value for LINEAR


# ── keyframes ───────────────────────────────────────────────────────────

def _find_fcurve(owner, data_path: str, index: int):
    owner.keyframe_insert(data_path=data_path, index=index, frame=1)
    action = owner.animation_data.action
    try:
        found = action.fcurves.find(data_path, index=index)
        if found is not None:
            return found
    except AttributeError:
        pass
    from bpy_extras import anim_utils

    bag = anim_utils.action_get_channelbag_for_slot(action, owner.animation_data.action_slot)
    return bag.fcurves.find(data_path, index=index)


def _compress(values: list[float], eps: float = 1e-4) -> list[int]:
    """Frames needed so linear interpolation reproduces the track within eps."""
    n = len(values)
    if n <= 2:
        return list(range(n))
    keep = [0]
    for i in range(1, n - 1):
        a, b, c = values[keep[-1]], values[i], values[i + 1]
        span = (i + 1) - keep[-1]
        predicted = a + (c - a) * ((i - keep[-1]) / span)
        if abs(predicted - b) > eps:
            keep.append(i)
    keep.append(n - 1)
    return keep


def key_track(owner, data_path: str, index: int, values: list[float]) -> None:
    if all(abs(v - values[0]) < 1e-6 for v in values):
        prop = getattr(owner, data_path)
        prop[index] = values[0]
        return
    fcurve = _find_fcurve(owner, data_path, index)
    keep = _compress(values)
    points = fcurve.keyframe_points
    points.clear()
    points.add(len(keep))
    co: list[float] = []
    for i in keep:
        co.extend((float(i + 1), float(values[i])))
    points.foreach_set("co", co)
    points.foreach_set("interpolation", [LINEAR] * len(keep))
    fcurve.update()


# ── scene ───────────────────────────────────────────────────────────────

def reset_scene() -> bpy.types.Scene:
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    return scene


def build(shot: dict):
    scene = reset_scene()
    look.configure_render(scene, width=shot["width"], height=shot["height"], fps=shot["fps"],
                          samples=shot.get("samples", 32),
                          motion_blur=shot.get("motion_blur", True))
    look.configure_world(scene)
    look.studio_lights(scale=1.0)
    look.floor(radius=5.5, z=0.0)

    prop = shot["prop"]
    if prop not in props.BUILDERS:
        raise ValueError(f"unknown prop {prop!r}")
    hover_z = catalog.CATALOG[prop]["hover_z"]
    body = props.empty("Body", None, (0, 0, hover_z), size=0.1)
    body.rotation_mode = "XYZ"
    handles = props.BUILDERS[prop](body)
    handles["axes_body"] = props.body_axes(body)
    handles["axes_world"] = props.world_axes()
    # The camera follows the craft, so a world frame fixed in space drifted out
    # of shot on long manoeuvres (cut off at the frame edge). It keeps the world
    # orientation, which is the point, and rides along with the craft's position.
    world = handles["axes_world"]
    world.location.z -= hover_z
    follow = world.constraints.new("COPY_LOCATION")
    follow.target = body
    follow.use_offset = True

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 50
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    target = props.empty("CamTarget", None, (0, 0, hover_z))
    track = cam.constraints.new("TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam
    for material in bpy.data.materials:
        if hasattr(material, "use_transparent_shadow"):
            material.use_transparent_shadow = True
    return scene, body, cam, target, handles


def apply_tracks(shot: dict, body, cam, target, handles) -> None:
    parts = catalog.prop_parts(shot["prop"])
    for key, channels in shot["tracks"].items():
        kind, _, name = key.partition(":")
        if kind == "body":
            for i, axis in enumerate(("x", "y", "z")):
                if axis in channels:
                    key_track(body, "location", i, channels[axis])
            if "roll" in channels:
                key_track(body, "rotation_euler", 0, channels["roll"])
            if "pitch" in channels:  # FRD pitch about +y_right = -y_blender
                key_track(body, "rotation_euler", 1, [-v for v in channels["pitch"]])
            if "yaw" in channels:  # FRD yaw about +z_down = -z_blender
                key_track(body, "rotation_euler", 2, [-v for v in channels["yaw"]])
        elif kind == "camera":
            for i, axis in enumerate(("x", "y", "z")):
                if axis in channels:
                    key_track(cam, "location", i, channels[axis])
                if f"t{axis}" in channels:
                    key_track(target, "location", i, channels[f"t{axis}"])
            if "lens" in channels:
                _key_lens(cam.data, channels["lens"])
        elif kind == "part":
            holder = bpy.data.objects[f"P:{name}"]
            if "explode" in channels:
                vector = parts[name]["explode"]
                for i in range(3):
                    if abs(vector[i]) > 1e-9:
                        key_track(holder, "location", i, [v * vector[i] for v in channels["explode"]])
            for obj in props.PART_OBJECTS[name]:
                if "highlight" in channels:
                    key_track(obj, "color", 0, channels["highlight"])
                if "alpha" in channels:
                    key_track(obj, "color", 3, channels["alpha"])
        elif kind == "rotor":
            index = int(name)
            if "angle" in channels:
                key_track(handles["rotors"][index], "rotation_euler", 2, channels["angle"])
            if "disc" in channels:
                key_track(handles["discs"][index], "color", 3, channels["disc"])
        elif kind == "joint":
            key_track(handles["joints"][name], "rotation_axis_angle", 0, channels["angle"])
        elif kind == "thrust":
            key_track(handles["thrust"][int(name)], "scale", 2, channels["length"])
        elif kind == "axes":
            holder = handles["axes_body"] if name == "body" else handles["axes_world"]
            for i in range(3):
                key_track(holder, "scale", i, channels["scale"])
        else:
            raise ValueError(f"unknown track {key!r}")


def _key_lens(camera_data, values: list[float]) -> None:
    if all(abs(v - values[0]) < 1e-6 for v in values):
        camera_data.lens = values[0]
        return
    for i in _compress(values, eps=1e-3):
        camera_data.lens = values[i]
        camera_data.keyframe_insert("lens", frame=i + 1)


# ── anchors ─────────────────────────────────────────────────────────────

def _part_of(obj) -> str | None:
    while obj is not None:
        if obj.name.startswith("P:"):
            return obj.name[2:]
        obj = obj.parent
    return None


def _blocks(obj, name: str) -> bool:
    """Whether a ray hit on ``obj`` hides the anchor of part ``name``."""
    if _part_of(obj) == name:
        return False
    if obj.color[3] < 0.5:  # faded or x-rayed
        return False
    return not obj.name.startswith(("disc", "T:", "axis."))


def _visible(scene, depsgraph, origin, target, name: str) -> float:
    direction = target - origin
    remaining = direction.length
    if remaining < 1e-6:
        return 1.0
    direction.normalize()
    start = origin.copy()
    for _ in range(8):
        hit, location, _n, _i, obj, _m = scene.ray_cast(depsgraph, start, direction,
                                                         distance=remaining - 0.03)
        if not hit:
            return 1.0
        if _blocks(obj, name):
            return 0.0
        step = (location - start).length + 1e-3
        start = location + direction * 1e-3
        remaining -= step
        if remaining <= 0.03:
            return 1.0
    return 1.0


def export_anchors(scene, cam, names: list[str], frames: int, path: str) -> None:
    width, height = scene.render.resolution_x, scene.render.resolution_y
    tracks: dict[str, list[list[float]]] = {name: [] for name in names}
    for frame in range(1, frames + 1):
        scene.frame_set(frame)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        origin = cam.matrix_world.translation.copy()
        for name in names:
            world = bpy.data.objects[f"A:{name}"].matrix_world.translation.copy()
            ndc = world_to_camera_view(scene, cam, world)
            visible = _visible(scene, depsgraph, origin, world, name)
            tracks[name].append([round(ndc.x * width, 2), round((1.0 - ndc.y) * height, 2),
                                 visible])
    # Written whole, then swapped in: the overlay starts as soon as this file exists.
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump({"width": width, "height": height, "fps": scene.render.fps,
                   "frames": frames, "anchors": tracks}, handle)
    os.replace(path + ".tmp", path)


# ── main ────────────────────────────────────────────────────────────────

def main(argv: list[str]) -> None:
    shot_path, out_dir = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    still = int(argv[argv.index("--still") + 1]) if "--still" in argv else None
    with open(shot_path, encoding="utf-8") as handle:
        shot = json.load(handle)
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    scene, body, cam, target, handles = build(shot)
    apply_tracks(shot, body, cam, target, handles)
    frames = int(shot["frames"])
    scene.frame_start, scene.frame_end = 1, frames
    built = time.time()
    if shot.get("anchors"):
        export_anchors(scene, cam, shot["anchors"], frames, os.path.join(out_dir, "anchors.json"))
    anchored = time.time()
    if still is not None:
        scene.frame_set(still)
        scene.render.filepath = os.path.join(out_dir, f"still_{still:04d}.png")
        bpy.ops.render.render(write_still=True)
    else:
        os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
        scene.render.filepath = os.path.join(out_dir, "frames", "f_")
        bpy.ops.render.render(animation=True)
    done = time.time()
    rendered = 1 if still is not None else frames
    with open(os.path.join(out_dir, "blender_timing.json"), "w", encoding="utf-8") as handle:
        json.dump({"build_s": round(built - started, 2), "anchors_s": round(anchored - built, 2),
                   "render_s": round(done - anchored, 2), "frames": rendered,
                   "s_per_frame": round((done - anchored) / max(rendered, 1), 3),
                   "engine": scene.render.engine, "blender": bpy.app.version_string}, handle)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
