"""Word overlap between two spoken lines (``src.utils.narration_flow.overlaps``).

The presenter uses it to refuse a written bridge that repeats the narration
spoken right before or after it.
"""

from src.utils.narration_flow import overlaps

DEFINE = "Think of a matrix as a rubber sheet. First we rotate it, then stretch it, then rotate it again."
RESTATE = "First we rotate it, then stretch it, then rotate it again. The top direction gives the best fit line."
FRESH = "Keep only the biggest stretch and you get the best rank one approximation of the data."


def test_overlap_share():
    assert overlaps("First we rotate it, then stretch it, then rotate it again.", DEFINE) == 1.0
    assert 0.2 < overlaps(RESTATE, DEFINE) < 0.5  # half restated, half new
    assert overlaps(FRESH, DEFINE) == 0.0
    assert overlaps("", DEFINE) == 0.0
