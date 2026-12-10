"""Spike 2: a large stylised fixed-wing drone with labelled parts, moving
control surfaces, an x-ray shell and an exploded view of the interior.
Built once; every motion is a transform (no per-frame rebuild).
Axes: x forward (nose), y left wing, z up.
"""
import numpy as np
from manim import *

X, Y, Z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


def block(w, d, h, color, at, opacity=1.0):
    return Prism(dimensions=[w, d, h]).set_fill(color, opacity).set_stroke(
        BLACK, width=0.4, opacity=0.4).move_to(np.array(at, dtype=float))


class DroneParts(ThreeDScene):
    def callouts(self, items):
        self.camera.reset_rotation_matrix()   # projection must use the current camera
        pts = [(it[0], self.camera.project_point(np.array(it[1], dtype=float))) for it in items]
        group = VGroup()
        for side_sign in (-1, 1):
            col = [(t, q) for t, q in pts if (q[0] >= 0) == (side_sign > 0)]
            col.sort(key=lambda tq: -tq[1][1])            # top to bottom
            n = len(col)
            for i, (text, q) in enumerate(col):
                y = 2.6 - i * (5.2 / max(n - 1, 1)) if n > 1 else q[1]
                label = Text(text, font_size=22)
                label.move_to([side_sign * 5.4, y, 0])
                edge = label.get_edge_center(LEFT if side_sign > 0 else RIGHT)
                line = Line(edge, [q[0], q[1], 0], stroke_width=2, color=YELLOW)
                dot = Dot([q[0], q[1], 0], radius=0.045, color=YELLOW)
                group.add(VGroup(label, line, dot))
        self.add_fixed_in_frame_mobjects(group)
        return group

    def construct(self):
        self.set_camera_orientation(phi=60 * DEGREES, theta=-62 * DEGREES, zoom=1.45)

        # Shell (opaque at first)
        fuselage = block(3.6, 0.6, 0.55, GREY_B, [0, 0, 0])
        nose = Cone(base_radius=0.3, height=0.5, direction=X).set_color(GREY_B).move_to([2.05, 0, 0])
        wing = block(0.9, 4.8, 0.06, GREY_A, [0.2, 0, 0.12])
        tailplane = block(0.5, 1.7, 0.05, GREY_A, [-1.55, 0, 0.1])
        fin = block(0.55, 0.05, 0.75, GREY_A, [-1.55, 0, 0.5])
        # Control surfaces, hinged at trailing edges
        ail_l = block(0.25, 1.4, 0.05, BLUE_C, [-0.375, 1.55, 0.12])
        ail_r = block(0.25, 1.4, 0.05, BLUE_C, [-0.375, -1.55, 0.12])
        elevator = block(0.2, 1.7, 0.045, BLUE_C, [-1.9, 0, 0.1])
        rudder = block(0.2, 0.045, 0.75, BLUE_C, [-1.925, 0, 0.5])
        motor = Cylinder(radius=0.13, height=0.22, direction=X, resolution=(1, 12)).set_color(GREY_D).move_to([2.4, 0, 0])
        prop = block(0.04, 1.0, 0.1, TEAL_C, [2.55, 0, 0])

        # Interior
        battery = block(1.0, 0.38, 0.26, YELLOW_D, [0.35, 0, -0.05])
        fc = block(0.42, 0.32, 0.06, GREEN_C, [-0.45, 0, 0.12])
        esc = block(0.32, 0.22, 0.08, RED_C, [1.25, 0, 0.0])
        gps = Cylinder(radius=0.14, height=0.05, direction=Z, resolution=(1, 12)).set_color(PURPLE_B).move_to([-1.0, 0, 0.18])

        interior = VGroup(battery, fc, esc, gps)
        shell = VGroup(fuselage, nose, wing, tailplane, fin)
        surfaces = VGroup(ail_l, ail_r, elevator, rudder)
        self.add(interior, shell, surfaces, motor, prop)

        title = Text("Fixed-wing drone: control surfaces", font_size=28).to_corner(UL)
        self.add_fixed_in_frame_mobjects(title)
        tags = self.callouts([
            ("Aileron", [-0.375, 1.55, 0.15], (-5.2, 2.4)),
            ("Elevator", [-1.9, 0.5, 0.12], (-5.2, -1.6)),
            ("Rudder", [-1.925, 0, 0.75], (-5.2, 0.6)),
            ("Propeller", [2.55, 0.4, 0.0], (4.6, 2.2)),
        ])
        self.play(LaggedStart(*[FadeIn(t) for t in tags], lag_ratio=0.2), run_time=1.0)

        hinge_l = np.array([-0.25, 1.55, 0.12])
        hinge_r = np.array([-0.25, -1.55, 0.12])
        self.play(FadeOut(tags), run_time=0.4)
        self.move_camera(phi=72 * DEGREES, theta=-128 * DEGREES, zoom=1.9,
                         frame_center=[-0.8, 0, 0.2], run_time=1.0)
        cap = Text("Ailerons: one up, one down = roll", font_size=26).to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(cap)
        self.play(FadeIn(cap), ail_l.animate.set_fill(YELLOW), ail_r.animate.set_fill(YELLOW), run_time=0.4)
        self.play(Rotate(ail_l, 30 * DEGREES, axis=Y, about_point=hinge_l),
                  Rotate(ail_r, -30 * DEGREES, axis=Y, about_point=hinge_r), run_time=0.9)
        self.play(Rotate(ail_l, -30 * DEGREES, axis=Y, about_point=hinge_l),
                  Rotate(ail_r, 30 * DEGREES, axis=Y, about_point=hinge_r),
                  ail_l.animate.set_fill(BLUE_C), ail_r.animate.set_fill(BLUE_C), run_time=0.7)
        cap2 = Text("Elevator up = nose up", font_size=26).to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(cap2)
        self.play(FadeOut(cap), run_time=0.25)
        self.play(FadeIn(cap2), elevator.animate.set_fill(YELLOW), run_time=0.25)
        self.play(Rotate(elevator, 28 * DEGREES, axis=Y, about_point=[-1.8, 0, 0.1]), run_time=0.8)
        self.play(Rotate(elevator, -28 * DEGREES, axis=Y, about_point=[-1.8, 0, 0.1]),
                  elevator.animate.set_fill(BLUE_C), run_time=0.6)
        cap3 = Text("Rudder over = yaw", font_size=26).to_edge(DOWN)
        self.add_fixed_in_frame_mobjects(cap3)
        self.play(FadeOut(cap2), run_time=0.25)
        self.play(FadeIn(cap3), rudder.animate.set_fill(YELLOW), run_time=0.25)
        self.play(Rotate(rudder, 32 * DEGREES, axis=Z, about_point=[-1.825, 0, 0.5]), run_time=0.8)
        self.play(Rotate(rudder, -32 * DEGREES, axis=Z, about_point=[-1.825, 0, 0.5]),
                  rudder.animate.set_fill(BLUE_C), FadeOut(cap3), run_time=0.6)
        self.move_camera(phi=60 * DEGREES, theta=-62 * DEGREES, zoom=1.45,
                         frame_center=[0, 0, 0], run_time=1.0)

        # X-ray the shell, then explode the interior
        title2 = Text("Inside: exploded view", font_size=28).to_corner(UL)
        self.play(FadeOut(title), run_time=0.3)
        self.add_fixed_in_frame_mobjects(title2)
        self.play(FadeIn(title2),
                  shell.animate.set_fill(opacity=0.12).set_stroke(opacity=0.25),
                  surfaces.animate.set_fill(opacity=0.25), run_time=0.8)
        self.play(battery.animate.shift(-1.3 * Z),
                  fc.animate.shift(1.1 * Z),
                  esc.animate.shift(0.9 * Z + 0.3 * X),
                  gps.animate.shift(1.6 * Z),
                  motor.animate.shift(0.7 * X), prop.animate.shift(1.0 * X),
                  run_time=1.4)
        parts = self.callouts([
            ("Battery", battery.get_center(), (4.4, -2.6)),
            ("Flight controller", fc.get_center(), (-4.6, 2.6)),
            ("ESC", esc.get_center(), (4.6, 1.4)),
            ("GPS", gps.get_center(), (-4.6, 0.4)),
            ("Motor", motor.get_center(), (4.8, -0.6)),
        ])
        self.play(LaggedStart(*[FadeIn(t) for t in parts], lag_ratio=0.15), run_time=1.0)
        self.wait(1.0)
