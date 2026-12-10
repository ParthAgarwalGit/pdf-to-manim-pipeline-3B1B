"""T1 spike: can plain Manim (ThreeDScene) draw a readable, dynamic quadrotor?

Hand-written, outside the pipeline. A planar-quadrotor model integrated with RK4
in numpy drives roll and lateral motion through a gust; rotors spin at speeds
from the model's thrust; thrust arrows scale with thrust.
"""
import numpy as np
from manim import *

M, G, ARM, IXX = 1.0, 9.81, 0.9, 0.08
DT = 1 / 30


def dynamics(state, t):
    # state: y (lateral), z, phi (roll), vy, vz, vphi
    y, z, phi, vy, vz, vphi = state
    gust = 2.5 if 0.6 < t < 1.6 else 0.0           # sideways push (N)
    # simple PD attitude/position controller back to hover at y=0
    phi_cmd = np.clip(-0.35 * (y) - 0.45 * vy, -0.5, 0.5)
    torque = 6.0 * (phi_cmd - phi) - 1.2 * vphi
    total = M * G / max(np.cos(phi), 0.6) + 4.0 * (0 - z) - 2.0 * vz
    f1 = 0.5 * total + torque / (2 * ARM)
    f2 = 0.5 * total - torque / (2 * ARM)
    ay = (-(f1 + f2) * np.sin(phi) + gust) / M
    az = ((f1 + f2) * np.cos(phi) - M * G) / M
    aphi = (f1 - f2) * ARM / IXX
    return np.array([vy, vz, vphi, ay, az, aphi]), (f1, f2)


def simulate(seconds):
    state = np.zeros(6)
    out = []
    t = 0.0
    for _ in range(int(seconds / DT) + 1):
        _, thrust = dynamics(state, t)
        out.append((t, state.copy(), thrust))
        k1, _ = dynamics(state, t)
        k2, _ = dynamics(state + DT / 2 * k1, t + DT / 2)
        k3, _ = dynamics(state + DT / 2 * k2, t + DT / 2)
        k4, _ = dynamics(state + DT * k3, t + DT)
        state = state + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += DT
    return out


def quadrotor():
    body = Prism(dimensions=[0.7, 0.7, 0.18]).set_color(GREY_B)
    parts = [body]
    rotors = []
    for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        tip = np.array([sx * ARM / np.sqrt(2), sy * ARM / np.sqrt(2), 0.0])
        arm = Line3D(ORIGIN, tip, thickness=0.04, color=GREY_C)
        hub = Cylinder(radius=0.05, height=0.12, direction=OUT).move_to(tip + 0.06 * OUT)
        hub.set_color(GREY_D)
        blade = VGroup(
            Prism(dimensions=[0.55, 0.06, 0.01]),
            Prism(dimensions=[0.06, 0.55, 0.01]),
        ).move_to(tip + 0.13 * OUT).set_color(BLUE_C)
        parts += [arm, hub, blade]
        rotors.append(blade)
    return VGroup(*parts), rotors


class DroneSpike(ThreeDScene):
    def construct(self):
        self.set_camera_orientation(phi=68 * DEGREES, theta=-60 * DEGREES, zoom=0.9)
        ground = NumberPlane(x_range=[-6, 6, 1], y_range=[-6, 6, 1],
                             background_line_style={"stroke_opacity": 0.25})
        self.add(ground)
        craft, rotors = quadrotor()
        self.add(craft)
        trace = simulate(3.0)
        clock = ValueTracker(0.0)
        title = Text("Gust from the left", font_size=30).to_corner(UL)
        self.add_fixed_in_frame_mobjects(title)

        def pose(mob):
            i = min(int(clock.get_value() / DT), len(trace) - 1)
            t, s, (f1, f2) = trace[i]
            fresh, fresh_rotors = quadrotor()
            for k, blade in enumerate(fresh_rotors):
                speed = (f1 if k < 2 else f2) * 9.0
                blade.rotate(speed * t, axis=OUT)
            fresh.rotate(s[2], axis=RIGHT)          # roll about x
            fresh.move_to(np.array([0.0, s[0], 1.5 + s[1]]))
            mob.become(fresh)

        craft.add_updater(pose)
        self.begin_ambient_camera_rotation(rate=0.15)
        self.play(clock.animate.set_value(3.0), run_time=3.0, rate_func=linear)
        craft.clear_updaters()
        self.stop_ambient_camera_rotation()
        self.wait(0.2)
