"""3D object shots: spec validation and the timeline compiler (no Blender needed)."""

import math

import pytest
from pydantic import ValidationError

from src.pipeline_v2.scene3d.blender import catalog
from src.pipeline_v2.scene3d.spec import ShotSpec
from src.pipeline_v2.scene3d.timeline import compile_shot, envelope


def _spec(prop, events, duration=6.0):
    return ShotSpec.model_validate({"prop": prop, "duration": duration, "fps": 30,
                                    "events": events})


def _at(track, seconds, fps=30):
    return track[int(seconds * fps)]


def test_unknown_part_is_rejected_with_the_known_names():
    with pytest.raises(ValidationError, match="known parts"):
        _spec("quadcopter", [{"action": "callout", "start": 0, "end": 2, "parts": ["rotor_9"]}])


def test_manoeuvre_and_joint_names_are_checked_per_prop():
    with pytest.raises(ValidationError, match="no manoeuvre"):
        _spec("fixed_wing", [{"action": "maneuver", "start": 0, "end": 2, "kind": "hover"}])
    with pytest.raises(ValidationError, match="no joint"):
        _spec("quadcopter", [{"action": "joint", "start": 0, "end": 2, "joint": "rudder",
                              "angle": 10}])
    with pytest.raises(ValidationError, match="at most"):
        _spec("fixed_wing", [{"action": "joint", "start": 0, "end": 2, "joint": "rudder",
                              "angle": 40}])


def test_event_must_start_inside_the_shot():
    with pytest.raises(ValidationError, match="after the shot ends"):
        _spec("quadcopter", [{"action": "title", "start": 7, "end": 8, "text": "x"}])


@pytest.mark.parametrize("direction, slow, fast", [
    ("positive", (1, 2), (3, 4)),  # roll right: slides p.17, slow 1 & 2, speed up 3 & 4
])
def test_quad_roll_follows_the_slides_motor_mixing(direction, slow, fast):
    shot = compile_shot(_spec("quadcopter", [
        {"action": "maneuver", "start": 0, "end": 6, "kind": "roll", "direction": direction}]))
    thrust = {i: _at(shot.blender["tracks"][f"thrust:{i}"]["length"], 3.0) for i in range(1, 5)}
    assert max(thrust[i] for i in slow) < min(thrust[i] for i in fast)
    roll = _at(shot.blender["tracks"]["body"]["roll"], 3.0)
    assert roll > 0  # FRD roll right: right side down
    assert _at(shot.blender["tracks"]["body"]["y"], 3.0) < 0  # drifts right (Blender -y)


def test_quad_pitch_forward_slows_the_front_pair():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "maneuver", "start": 0, "end": 6, "kind": "pitch", "direction": "negative"}]))
    thrust = {i: _at(shot.blender["tracks"][f"thrust:{i}"]["length"], 3.0) for i in range(1, 5)}
    assert max(thrust[1], thrust[4]) < min(thrust[2], thrust[3])  # slides: slow 1 & 4
    assert _at(shot.blender["tracks"]["body"]["pitch"], 3.0) < 0  # nose down
    assert _at(shot.blender["tracks"]["body"]["x"], 3.0) > 0  # moves forward


def test_quad_yaw_speeds_up_props_1_and_3_and_holds_the_new_heading():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "maneuver", "start": 0, "end": 4, "kind": "yaw"}], duration=6.0))
    tracks = shot.blender["tracks"]
    thrust = {i: _at(tracks[f"thrust:{i}"]["length"], 2.0) for i in range(1, 5)}
    assert min(thrust[1], thrust[3]) > max(thrust[2], thrust[4])  # slides: speed up 1 & 3
    yaw = tracks["body"]["yaw"]
    assert yaw[-1] == pytest.approx(math.radians(80 * 0.6), rel=1e-3)
    assert _at(yaw, 5.0) == pytest.approx(yaw[-1])


def test_thrust_follows_omega_squared():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "maneuver", "start": 0, "end": 6, "kind": "climb", "magnitude": 1.0}]))
    length = _at(shot.blender["tracks"]["thrust:1"]["length"], 3.0)
    assert length == pytest.approx(0.32 * 1.25 ** 2, rel=1e-6)


def test_rotors_spin_the_catalogue_way_and_rest_when_idle():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "maneuver", "start": 1, "end": 5, "kind": "hover"}]))
    tracks = shot.blender["tracks"]
    for i, rotor in catalog.prop_rotors("quadcopter").items():
        angles = tracks[f"rotor:{i}"]["angle"]
        assert angles[0] == pytest.approx(catalog.REST_ANGLE * i)
        assert (angles[-1] - angles[0]) * rotor["sign"] > 0
        assert tracks[f"rotor:{i}"]["disc"][0] == 0.0
    per_frame = abs(tracks["rotor:1"]["angle"][91] - tracks["rotor:1"]["angle"][90])
    assert per_frame < math.pi / 2  # two-blade prop never strobes backwards


def test_fixed_wing_roll_deflects_ailerons_oppositely_and_lights_them():
    shot = compile_shot(_spec("fixed_wing", [
        {"action": "maneuver", "start": 0, "end": 6, "kind": "roll"}]))
    tracks = shot.blender["tracks"]
    right = _at(tracks["joint:aileron_right"]["angle"], 3.0)
    left = _at(tracks["joint:aileron_left"]["angle"], 3.0)
    assert right == pytest.approx(-left) and right > 0  # right trailing edge up
    assert abs(math.degrees(right)) <= catalog.prop_joints("fixed_wing")["aileron_right"]["limit"]
    assert _at(tracks["part:aileron_right"]["highlight"], 3.0) > 0.5
    assert _at(tracks["body"]["roll"], 3.0) > 0
    assert "joint:elevator" not in tracks


def test_xray_defaults_to_the_props_shell_and_explode_lifts_the_craft():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "xray", "start": 0, "end": 3, "opacity": 0.1},
        {"action": "explode", "start": 2, "end": 6}]))
    tracks = shot.blender["tracks"]
    assert _at(tracks["part:canopy"]["alpha"], 1.5) == pytest.approx(0.1)
    assert "alpha" not in tracks.get("part:battery", {})
    hover = catalog.CATALOG["quadcopter"]["hover_z"]
    assert _at(tracks["body"]["z"], 4.0) > hover + 0.3


def test_camera_aims_at_the_middle_of_the_exploded_stack():
    shot = compile_shot(_spec("quadcopter", [{"action": "explode", "start": 0, "end": 6}]))
    tracks = shot.blender["tracks"]
    lifts = [p["explode"][2] for p in catalog.prop_parts("quadcopter").values()]
    centre = (max(lifts) + min(lifts)) / 2
    aim = _at(tracks["camera"]["tz"], 3.0) - _at(tracks["body"]["z"], 3.0)
    assert aim == pytest.approx(centre - 0.05, abs=1e-6)


def test_callout_anchors_and_default_labels_reach_the_overlay():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "callout", "start": 0, "end": 3, "parts": ["motor_1", "battery"],
         "labels": {"battery": "LiPo battery"}},
        {"action": "caption", "start": 1, "end": 2, "text": "Parts"}]))
    assert shot.anchors == ["battery", "motor_1"]
    assert shot.blender["anchors"] == ["battery", "motor_1"]
    labels = shot.overlay["callouts"][0]["labels"]
    assert labels == {"motor_1": "Motor 1", "battery": "LiPo battery"}
    assert shot.overlay["frames"] == 180


def test_camera_widens_while_callouts_are_up():
    shot = compile_shot(_spec("quadcopter", [
        {"action": "callout", "start": 3, "end": 6, "parts": ["gps"]}]))
    cam = shot.blender["tracks"]["camera"]

    def distance(f):
        return math.dist((cam["x"][f], cam["y"][f], cam["z"][f]),
                         (cam["tx"][f], cam["ty"][f], cam["tz"][f]))

    assert distance(int(4.5 * 30)) > distance(30) * 1.2


def test_every_track_has_one_value_per_frame():
    shot = compile_shot(_spec("fixed_wing", [
        {"action": "maneuver", "start": 0, "end": 5, "kind": "yaw"},
        {"action": "joint", "start": 1, "end": 2, "joint": "elevator", "angle": -15},
        {"action": "axes", "start": 0, "end": 2, "frame": "body"},
        {"action": "attitude", "start": 2, "end": 5, "yaw": 30, "pitch": 10, "roll": 5,
         "sequence": "yaw_pitch_roll"}]))
    frames = shot.blender["frames"]
    for key, channels in shot.blender["tracks"].items():
        for name, values in channels.items():
            assert len(values) == frames, (key, name)


def test_envelope_is_zero_outside_and_one_inside():
    assert envelope(0.0, 1.0, 3.0) == 0.0
    assert envelope(2.0, 1.0, 3.0) == 1.0
    assert 0.0 < envelope(1.2, 1.0, 3.0) < 1.0


def test_labels_are_reordered_when_height_order_would_cross():
    from src.pipeline_v2.scene3d.callout_layout import order_labels, segments_cross

    # Right column, anchors well below their labels: the nearer part is a little
    # higher, so plain height order gives it the top label and the far part's
    # leader, from the slot below, passes over it.
    slots = [0.0, -0.6]
    edge = 5.6
    near, far = (5.0, -2.0), (1.0, -2.1)
    tracks = [[near], [far]]
    assert segments_cross((edge, slots[0]), near, (edge, slots[1]), far)  # height order crosses
    order = order_labels(slots, tracks, edge)
    leaders = [((edge, slots[k]), tracks[i][0]) for k, i in enumerate(order)]
    assert order == [1, 0]
    assert not segments_cross(*leaders[0], *leaders[1])


def test_label_order_follows_parts_that_swap_during_the_callout():
    from src.pipeline_v2.scene3d.callout_layout import order_labels

    slots = [1.0, 0.0]
    edge = 5.6
    # Item 0 starts higher but spends most of the window below item 1.
    tracks = [[(1.0, 0.6)] + [(1.0, -0.6)] * 9, [(1.5, 0.4)] + [(1.5, 0.8)] * 9]
    assert order_labels(slots, tracks, edge) == [1, 0]


def test_segments_cross_ignores_touching_ends():
    from src.pipeline_v2.scene3d.callout_layout import segments_cross

    assert segments_cross((0, 0), (2, 2), (0, 2), (2, 0))
    assert not segments_cross((0, 0), (1, 1), (1, 1), (2, 0))
    assert not segments_cross((0, 0), (1, 0), (0, 1), (1, 1))
