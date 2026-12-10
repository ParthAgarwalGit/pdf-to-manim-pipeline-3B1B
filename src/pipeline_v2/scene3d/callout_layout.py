"""Which label goes in which column slot, so leader lines do not cross while parts move.

Pure geometry, no Manim: the overlay scene calls it once per callout column.
"""

from __future__ import annotations

from itertools import permutations
from typing import Sequence

Point = tuple[float, float]


def _orientation(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Whether the open segments p1-p2 and q1-q2 cross (touching ends do not count)."""

    d1, d2 = _orientation(q1, q2, p1), _orientation(q1, q2, p2)
    d3, d4 = _orientation(p1, p2, q1), _orientation(p1, p2, q2)
    return d1 * d2 < 0 and d3 * d4 < 0


def order_labels(slots: Sequence[float], tracks: Sequence[Sequence[Point]],
                 edge_x: float) -> list[int]:
    """Item index for each slot, top slot first.

    ``slots`` are the label heights, ``tracks[i]`` the anchor of item ``i`` at
    each sampled frame, and every leader starts at ``(edge_x, slot)``. The order
    whose leaders cross least over all frames wins, then the one with the
    shortest total climb from label to anchor, then the plain height order.
    """

    n = len(slots)
    if n <= 1:
        return list(range(n))
    frames = min(len(track) for track in tracks)

    def cost(order: tuple[int, ...]) -> tuple[int, float]:
        crossings = 0
        for f in range(frames):
            leaders = [((edge_x, slots[k]), tracks[item][f]) for k, item in enumerate(order)]
            for a in range(n):
                for b in range(a + 1, n):
                    crossings += segments_cross(*leaders[a], *leaders[b])
        climb = sum(abs(slots[k] - tracks[item][0][1]) for k, item in enumerate(order))
        return crossings, round(climb, 6)

    return list(min(permutations(range(n)), key=lambda order: (cost(order), order)))
