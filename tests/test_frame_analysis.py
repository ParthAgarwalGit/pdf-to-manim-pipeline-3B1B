"""Frame-level checks on rendered previews (``src.utils.frame_analysis``).

Pure-function tests on synthetic PIL images: blank and static frames,
frame differences, and ink hugging the frame border.
"""

import numpy as np
from PIL import Image

from src.utils.frame_analysis import (
    analyze_keyframes,
    border_ink_fraction,
    mean_abs_diff,
    nonblank_fraction,
)


def black_frame(size=(64, 64)) -> Image.Image:
    return Image.new("RGB", size, (0, 0, 0))


def bg_frame(size=(64, 64)) -> Image.Image:
    """3B1B dark background (#1C1C1C) — must count as blank."""
    return Image.new("RGB", size, (28, 28, 28))


def circle_frame(offset=0, size=(64, 64)) -> Image.Image:
    """Dark background with a bright square 'shape' whose position can vary."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = (28, 28, 28)
    x = 10 + offset
    arr[20:40, x:x + 20] = (88, 196, 221)  # 3B1B blue block
    return Image.fromarray(arr)


def _frame_with_block(x0, x1, y0, y1, size=(100, 100)):
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = (20, 20, 20)  # dark background
    arr[y0:y1, x0:x1] = (200, 200, 200)
    return Image.fromarray(arr)


class TestFrameFunctions:
    def test_black_frame_has_zero_nonblank_fraction(self):
        assert nonblank_fraction(black_frame()) == 0.0

    def test_3b1b_background_counts_as_blank(self):
        assert nonblank_fraction(bg_frame()) == 0.0

    def test_drawn_shape_is_detected(self):
        frac = nonblank_fraction(circle_frame())
        assert frac > 0.05  # 20x20 block on 64x64 ≈ 0.098

    def test_mean_abs_diff_zero_for_identical_frames(self):
        f = circle_frame()
        assert mean_abs_diff(f, f) == 0.0

    def test_mean_abs_diff_positive_for_moved_shape(self):
        assert mean_abs_diff(circle_frame(0), circle_frame(20)) > 2.0

    def test_mismatched_sizes_are_maximally_different(self):
        assert mean_abs_diff(black_frame((64, 64)), black_frame((32, 32))) == 255.0


class TestAnalyzeKeyframes:
    def test_all_blank_frames_flagged_empty_and_mostly_empty(self):
        report = analyze_keyframes([bg_frame() for _ in range(4)])
        assert report.empty_frame_indices == [0, 1, 2, 3]
        assert report.mostly_empty is True

    def test_identical_drawn_frames_are_static_not_empty(self):
        f = circle_frame()
        report = analyze_keyframes([f, f, f, f])
        assert report.empty_frame_indices == []
        assert report.is_static is True
        assert report.mostly_empty is False

    def test_moving_shape_is_neither_empty_nor_static(self):
        frames = [circle_frame(offset=i * 10) for i in range(4)]
        report = analyze_keyframes(frames)
        assert report.empty_frame_indices == []
        assert report.is_static is False

    def test_single_frame_cannot_be_static(self):
        report = analyze_keyframes([circle_frame()])
        assert report.is_static is False

    def test_empty_input_yields_empty_report(self):
        report = analyze_keyframes([])
        assert report.frame_count == 0
        assert report.mostly_empty is False
        assert report.is_static is False


class TestBorderInk:
    def test_centered_content_scores_near_zero(self):
        frame = _frame_with_block(40, 60, 40, 60)
        assert border_ink_fraction(frame) == 0.0

    def test_edge_hugging_content_scores_high(self):
        frame = _frame_with_block(96, 100, 20, 80)  # strip on the right edge
        assert border_ink_fraction(frame) > 0.9

    def test_empty_frame_scores_zero(self):
        arr = np.zeros((50, 50, 3), dtype=np.uint8)
        assert border_ink_fraction(Image.fromarray(arr)) == 0.0

    def test_report_flags_clipped_frames(self):
        clipped = _frame_with_block(96, 100, 10, 90)
        centered = _frame_with_block(40, 60, 40, 60)
        report = analyze_keyframes([centered, clipped, centered, clipped])
        assert report.edge_clipped
        assert report.edge_clipped_indices == [1, 3]

    def test_report_clean_for_centered_frames(self):
        frames = [_frame_with_block(30 + i, 60 + i, 40, 60) for i in range(4)]
        report = analyze_keyframes(frames)
        assert not report.edge_clipped
