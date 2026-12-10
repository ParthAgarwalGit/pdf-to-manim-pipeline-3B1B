"""Transparent Manim overlay for a 3D object shot (trusted code, not generated).

Reads the overlay plan and Blender's per-frame anchor positions from the files
named in PDF2MANIM_OVERLAY_PLAN and PDF2MANIM_OVERLAY_ANCHORS. Labels are laid
out once per callout in two columns, in the order whose leader lines cross
least while the parts move; each leader line then follows its part frame by
frame.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, Circle, Dot, Line, MathTex, RoundedRectangle, Scene, Text,
                   ValueTracker, VGroup, config, linear)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from callout_layout import order_labels  # noqa: E402  (manim loads this file by path)

LABEL_FONT = 26
CAPTION_FONT = 30
TITLE_FONT = 34
EQUATION_FONT = 40
LEADER = "#FFE066"
PANEL = "#0C0E12"
MIN_GAP = 0.62
COLUMN_X = 6.75


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def envelope(t: float, start: float, end: float, ramp: float = 0.35) -> float:
    if t <= start or t >= end:
        return 0.0
    r = min(ramp, (end - start) / 2.0)
    return _smooth((t - start) / r) * _smooth((end - t) / r)


def spread(targets: list[float], low: float, high: float, gap: float) -> list[float]:
    """Move sorted-descending y targets apart by ``gap`` while staying in [low, high]."""
    ys = [min(high, max(low, y)) for y in targets]
    for i in range(1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - gap)
    overflow = low - ys[-1] if ys else 0.0
    if overflow > 0:
        ys = [y + overflow for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = max(ys[i], ys[i + 1] + gap)
    return ys


def _show(group, members, alpha: float) -> None:
    """Hold ``members`` in ``group`` only while visible: Cairo draws every shape on
    every frame, opacity 0 included, and hidden glyphs were most of the render time."""
    group.submobjects = list(members) if alpha > 0.0 else []


class ShotOverlay(Scene):
    def construct(self):
        with open(os.environ["PDF2MANIM_OVERLAY_PLAN"], encoding="utf-8") as handle:
            plan = json.load(handle)
        anchors_path = os.environ.get("PDF2MANIM_OVERLAY_ANCHORS")
        anchors = {"anchors": {}, "width": plan["width"], "height": plan["height"]}
        if anchors_path and os.path.exists(anchors_path):
            with open(anchors_path, encoding="utf-8") as handle:
                anchors = json.load(handle)
        fps, frames = plan["fps"], plan["frames"]
        width, height = anchors["width"], anchors["height"]
        fw, fh = config.frame_width, config.frame_height

        def point(name: str, frame: int) -> tuple[np.ndarray, float]:
            track = anchors["anchors"][name]
            px, py, visible = track[max(0, min(len(track) - 1, frame))]
            return np.array([(px / width - 0.5) * fw, (0.5 - py / height) * fh, 0.0]), visible

        clock = ValueTracker(0.0)
        duration = frames / fps

        # Equations sit top right; while one shows, the right label column
        # starts below it.
        equation_spans = [(item["start"], item["end"], self._equation(clock, item, fw))
                          for item in plan.get("equations", [])]

        for callout in plan["callouts"]:
            start_frame = int(round(callout["start"] * fps)) + int(0.4 * fps)
            entries = []
            for part in callout["parts"]:
                anchor, _ = point(part, start_frame)
                entries.append((part, callout["labels"][part], anchor))
            columns = {-1: [], 1: []}
            for entry in entries:
                columns[-1 if entry[2][0] < 0 else 1].append(entry)
            end_frame = max(start_frame, int(round(callout["end"] * fps)) - 1)
            samples = range(start_frame, end_frame + 1, max(1, fps // 5))
            for side, items in columns.items():
                items.sort(key=lambda item: -item[2][1])
                top = fh / 2 - 1.35
                if side == 1:
                    top = min([top] + [bottom - 0.45 for s, e, bottom in equation_spans
                                       if s < callout["end"] and callout["start"] < e])
                ys = spread([item[2][1] for item in items], -fh / 2 + 1.0, top, MIN_GAP)
                # Parts move while their labels stay put, so the height order at
                # the start can cross later: pick the order that crosses least.
                tracks = [[tuple(point(part, f)[0][:2]) for f in samples] for part, _t, _a in items]
                order = order_labels(ys, tracks, side * (COLUMN_X - 1.1))
                for slot, index in enumerate(order):
                    part, text, _anchor = items[index]
                    self._callout(clock, callout, part, text, side, ys[slot], point, fps)

        for caption in plan["captions"]:
            self._panel_text(clock, caption, CAPTION_FONT, lambda m: m.to_edge(DOWN, buff=0.45))
        for title in plan["titles"]:
            self._panel_text(clock, title, TITLE_FONT, lambda m: m.to_corner(UP + LEFT, buff=0.45),
                             panel=False)

        self.add(clock)
        self.play(clock.animate.set_value(duration), run_time=duration, rate_func=linear)

    def _callout(self, clock, callout, part, text, side, y, point, fps):
        label = Text(text, font_size=LABEL_FONT, color="#F4F6F8")
        box = RoundedRectangle(corner_radius=0.09, width=label.width + 0.36,
                               height=label.height + 0.24, stroke_color=LEADER, stroke_width=1.4,
                               fill_color=PANEL, fill_opacity=0.78)
        x = side * (COLUMN_X - box.width / 2)
        box.move_to([x, y, 0])
        label.move_to(box)
        edge = box.get_edge_center(LEFT if side > 0 else RIGHT)
        line = Line(edge, edge + RIGHT * 0.01, stroke_color=LEADER, stroke_width=2.4)
        dot = Dot(radius=0.05, color=LEADER)
        ring = Circle(radius=0.1, stroke_color=LEADER, stroke_width=2.0)
        group = VGroup(box, label, line, dot, ring)

        def update(_mob):
            t = clock.get_value()
            a = envelope(t, callout["start"], callout["end"])
            frame = int(t * fps)
            anchor, visible = point(part, frame)
            dim = 1.0 if visible > 0.5 else 0.45
            line.put_start_and_end_on(edge, anchor if np.linalg.norm(anchor - edge) > 0.02
                                      else edge + RIGHT * 0.02)
            dot.move_to(anchor)
            ring.move_to(anchor)
            box.set_fill(opacity=0.78 * a).set_stroke(opacity=a)
            label.set_opacity(a)
            line.set_stroke(opacity=a * dim)
            dot.set_fill(opacity=a * dim)
            ring.set_stroke(opacity=a * dim)
            _show(group, members, a)

        members = list(group.submobjects)
        group.add_updater(update)
        update(group)
        self.add(group)

    def _equation(self, clock, item, fw):
        tex = MathTex(item["latex"], font_size=EQUATION_FONT, color="#F4F6F8")
        if tex.width > fw * 0.48:
            tex.scale_to_fit_width(fw * 0.48)
        tex.to_corner(UP + RIGHT, buff=0.5)
        box = RoundedRectangle(corner_radius=0.12, width=tex.width + 0.5, height=tex.height + 0.36,
                               stroke_color=LEADER, stroke_width=1.2, fill_color=PANEL,
                               fill_opacity=0.78).move_to(tex)
        group = VGroup(box, tex)

        def update(_mob):
            a = envelope(clock.get_value(), item["start"], item["end"], 0.3)
            tex.set_opacity(a)
            box.set_fill(opacity=0.78 * a).set_stroke(opacity=a)
            _show(group, members, a)

        members = list(group.submobjects)
        group.add_updater(update)
        update(group)
        self.add(group)
        return box.get_bottom()[1]

    def _panel_text(self, clock, item, size, place, panel=True):
        label = Text(item["text"], font_size=size, color="#F4F6F8")
        place(label)
        parts = [label]
        box = None
        if panel:
            box = RoundedRectangle(corner_radius=0.12, width=label.width + 0.5,
                                   height=label.height + 0.3, stroke_width=0,
                                   fill_color=PANEL, fill_opacity=0.7).move_to(label)
            parts.insert(0, box)
        group = VGroup(*parts)

        def update(_mob):
            a = envelope(clock.get_value(), item["start"], item["end"], 0.3)
            label.set_opacity(a)
            if box is not None:
                box.set_fill(opacity=0.7 * a)
            _show(group, members, a)

        members = list(group.submobjects)
        group.add_updater(update)
        update(group)
        self.add(group)
