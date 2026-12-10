"""Prop catalogue shared by the pipeline and Blender (pure Python, no bpy).

Coordinates are Blender's: x forward, y left, z up. Attitude, drift and
manoeuvre directions are in the body frame the course slides use (FRD:
x forward, y right, z down); the timeline converts them.

Each prop lists:
  parts      label, anchor (a point on a usually visible surface), explode
             offset, and flags (shell = x-ray target, interior)
  rotors     position, spin axis ("z" up or "x" forward), on-screen spin sign
  joints     hinged parts: hinge origin, axis, travel limit in degrees;
             a positive angle is trailing edge up (ailerons, elevator) or
             trailing edge right (rudder)
  manoeuvres per kind, at magnitude 1 and positive direction: rotor speed
             deltas (fraction of hover speed), joint deflections (fraction
             of the limit), attitude (roll, pitch, yaw degrees), drift
             (forward, right, down metres), and whether the heading holds
The quadcopter's motor numbering follows the X layout in the course slides:
1 front-right, 2 rear-right, 3 rear-left, 4 front-left; diagonal pairs (1, 3)
and (2, 4) spin the same way.
"""

from __future__ import annotations

import math

ARM = 1.0
_C = ARM / math.sqrt(2.0)

QUAD_MOTORS = {
    1: {"xy": (_C, -_C), "spin": "CCW"},
    2: {"xy": (-_C, -_C), "spin": "CW"},
    3: {"xy": (-_C, _C), "spin": "CCW"},
    4: {"xy": (_C, _C), "spin": "CW"},
}
MOTOR_TOP_Z = 0.16  # propeller plane
REST_ANGLE = 0.4    # rotor i rests at REST_ANGLE * i radians


def _unit(x: float, y: float) -> tuple[float, float]:
    length = math.hypot(x, y) or 1.0
    return x / length, y / length


def _quad_parts() -> dict[str, dict]:
    parts: dict[str, dict] = {
        "frame": {"label": "Frame", "anchor": (0.18, -0.21, 0.02), "explode": (0, 0, 0)},
        "canopy": {"label": "Canopy", "anchor": (0.12, -0.10, 0.31), "explode": (0, 0, 0.62),
                   "shell": True},
        "gps": {"label": "GPS", "anchor": (-0.05, 0.0, 0.52), "explode": (0, 0, 1.05)},
        "flight_controller": {"label": "Flight controller", "anchor": (0.02, 0.01, 0.185),
                              "explode": (0, 0, 0.34), "interior": True},
        "battery": {"label": "Battery", "anchor": (0.12, -0.107, -0.08),
                    "explode": (0, 0, -0.42)},
        "landing_gear": {"label": "Landing gear", "anchor": (0.0, -0.27, -0.32),
                         "explode": (0, 0, -0.70)},
    }
    for index, motor in QUAD_MOTORS.items():
        ux, uy = _unit(*motor["xy"])
        mx, my = motor["xy"]
        parts[f"arm_{index}"] = {"label": "Arm", "anchor": (mx * 0.55, my * 0.55, 0.025),
                                 "explode": (ux * 0.16, uy * 0.16, 0)}
        parts[f"esc_{index}"] = {"label": "ESC", "anchor": (ux * 0.27, uy * 0.27, 0.04),
                                 "explode": (ux * 0.38, uy * 0.38, 0.16), "interior": True}
        parts[f"motor_{index}"] = {"label": f"Motor {index}",
                                   "anchor": (mx + ux * 0.085, my + uy * 0.085, 0.09),
                                   "explode": (ux * 0.32, uy * 0.32, 0.10)}
        parts[f"prop_{index}"] = {"label": f"Propeller {index}",
                                  "anchor": (mx, my, MOTOR_TOP_Z + 0.02),
                                  "explode": (ux * 0.32, uy * 0.32, 0.48)}
    return parts


def _quad() -> dict:
    return {
        "description": "X-layout quadcopter: four motors and propellers on arms, canopy over "
                       "the flight controller, GPS mast, battery and landing gear",
        "parts": _quad_parts(),
        "rotors": {i: {"pos": (m["xy"][0], m["xy"][1], MOTOR_TOP_Z), "axis": "z",
                       "sign": -1.0 if m["spin"] == "CW" else 1.0, "spin": m["spin"],
                       "radius": 0.42}
                   for i, m in QUAD_MOTORS.items()},
        "joints": {},
        "hover_z": 0.75,
        "radius": 1.45,
        "azimuths": {"hero": -66.0, "rear_quarter": -118.0},  # keep arms off the camera axis
        "default_xray": ["canopy"],
        "manoeuvres": {
            "hover": {},
            "climb": {"rotors": {1: 1, 2: 1, 3: 1, 4: 1}, "drift": (0, 0, -0.45)},
            # roll right: right pair (1, 2) slows, left pair (3, 4) speeds up
            "roll": {"rotors": {1: -1, 2: -1, 3: 1, 4: 1}, "attitude": (26, 0, 0),
                     "drift": (0, 0.9, 0)},
            # nose up: front pair (1, 4) speeds up, rear pair (2, 3) slows
            "pitch": {"rotors": {1: 1, 2: -1, 3: -1, 4: 1}, "attitude": (0, 26, 0),
                      "drift": (-0.9, 0, 0)},
            # nose right: CCW pair (1, 3) speeds up; its reaction torque turns the body CW
            "yaw": {"rotors": {1: 1, 2: -1, 3: 1, 4: -1}, "attitude": (0, 0, 80),
                    "hold_heading": True},
        },
    }


# ── fixed wing ──────────────────────────────────────────────────────────

WING_Z = 0.065
WING_LE = 0.10
WING_TE = -0.20       # inner panel trailing edge
AILERON_HINGE = -0.135
TAIL_LE = -0.93
ELEVATOR_HINGE = -1.065
RUDDER_HINGE = -1.075


def _fixed_wing() -> dict:
    parts = {
        "fuselage": {"label": "Fuselage", "anchor": (0.30, -0.075, 0.075),
                     "explode": (0, 0, 0), "shell": True},
        "wing_right": {"label": "Wing", "anchor": (-0.02, -0.78, WING_Z + 0.02),
                       "explode": (0, -0.38, 0.30)},
        "wing_left": {"label": "Wing", "anchor": (-0.02, 0.78, WING_Z + 0.02),
                      "explode": (0, 0.38, 0.30)},
        "aileron_right": {"label": "Aileron", "anchor": (-0.165, -0.82, WING_Z + 0.006),
                          "explode": (-0.16, -0.46, 0.30)},
        "aileron_left": {"label": "Aileron", "anchor": (-0.165, 0.82, WING_Z + 0.006),
                         "explode": (-0.16, 0.46, 0.30)},
        "h_stab": {"label": "Horizontal stabiliser", "anchor": (-0.99, -0.24, 0.035),
                   "explode": (-0.30, 0, 0)},
        "elevator": {"label": "Elevator", "anchor": (-1.09, -0.22, 0.03),
                     "explode": (-0.46, 0, 0)},
        "v_stab": {"label": "Vertical fin", "anchor": (-0.99, -0.012, 0.20),
                   "explode": (-0.30, 0, 0.18)},
        "rudder": {"label": "Rudder", "anchor": (-1.10, -0.006, 0.17),
                   "explode": (-0.46, 0, 0.18)},
        "motor": {"label": "Motor", "anchor": (0.715, -0.05, 0.02), "explode": (0.42, 0, 0)},
        "prop": {"label": "Propeller", "anchor": (0.80, 0.0, 0.0), "explode": (0.70, 0, 0)},
        "battery": {"label": "Battery", "anchor": (0.32, -0.02, 0.035),
                    "explode": (0.10, 0, -0.50), "interior": True},
        "esc": {"label": "ESC", "anchor": (0.53, -0.01, -0.005),
                "explode": (0.30, 0, -0.30), "interior": True},
        "flight_controller": {"label": "Flight controller", "anchor": (0.0, -0.01, 0.018),
                              "explode": (0, 0, 0.45), "interior": True},
        "gps": {"label": "GPS", "anchor": (-0.30, 0.0, 0.135), "explode": (0, 0, 0.62)},
        "servo_right": {"label": "Servo", "anchor": (-0.06, -0.62, WING_Z + 0.02),
                        "explode": (0, -0.30, 0.55), "interior": True},
        "servo_left": {"label": "Servo", "anchor": (-0.06, 0.62, WING_Z + 0.02),
                       "explode": (0, 0.30, 0.55), "interior": True},
        "servo_tail": {"label": "Tail servos", "anchor": (-0.22, -0.02, 0.03),
                       "explode": (0, 0, 0.30), "interior": True},
        "pushrods": {"label": "Pushrods", "anchor": (-0.62, -0.02, 0.012),
                     "explode": (-0.12, 0, 0.18), "interior": True},
    }
    return {
        "description": "Fixed-wing drone: fuselage pod and tail boom, wing with ailerons, "
                       "tailplane with elevator, fin with rudder, nose motor and propeller",
        "parts": parts,
        "rotors": {1: {"pos": (0.80, 0.0, 0.0), "axis": "x", "sign": 1.0, "spin": "CW",
                       "radius": 0.24}},
        "joints": {
            "aileron_right": {"part": "aileron_right", "origin": (AILERON_HINGE, 0, WING_Z),
                              "axis": (0, 1, 0), "limit": 25},
            "aileron_left": {"part": "aileron_left", "origin": (AILERON_HINGE, 0, WING_Z),
                             "axis": (0, 1, 0), "limit": 25},
            "elevator": {"part": "elevator", "origin": (ELEVATOR_HINGE, 0, 0.022),
                         "axis": (0, 1, 0), "limit": 25},
            "rudder": {"part": "rudder", "origin": (RUDDER_HINGE, 0, 0.0),
                       "axis": (0, 0, 1), "limit": 28},
        },
        "hover_z": 0.95,
        "radius": 1.1,
        "azimuths": {"hero": -40.0, "rear_quarter": -150.0},
        "default_xray": ["fuselage"],
        "manoeuvres": {
            "cruise": {},
            "climb": {"rotors": {1: 1}, "joints": {"elevator": 0.45},
                      "attitude": (0, 12, 0), "drift": (0, 0, -0.30)},
            # roll right: right aileron up, left aileron down
            "roll": {"joints": {"aileron_right": 1, "aileron_left": -1},
                     "attitude": (35, 0, 0), "drift": (0, 0.30, 0)},
            # nose up: elevator trailing edge up pushes the tail down
            "pitch": {"joints": {"elevator": 1}, "attitude": (0, 18, 0),
                      "drift": (0, 0, -0.25)},
            # nose right: rudder trailing edge right pushes the tail left
            "yaw": {"joints": {"rudder": 1}, "attitude": (0, 0, 22),
                    "drift": (0, 0.15, 0)},
        },
    }


CATALOG: dict[str, dict] = {
    "quadcopter": _quad(),
    "fixed_wing": _fixed_wing(),
}


def prop_parts(prop: str) -> dict[str, dict]:
    return CATALOG[prop]["parts"]


def prop_rotors(prop: str) -> dict[int, dict]:
    return CATALOG[prop].get("rotors", {})


def prop_joints(prop: str) -> dict[str, dict]:
    return CATALOG[prop].get("joints", {})


def prop_manoeuvres(prop: str) -> dict[str, dict]:
    return CATALOG[prop]["manoeuvres"]
