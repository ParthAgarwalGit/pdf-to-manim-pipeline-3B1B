"""Small media fixtures shared by the tests that build real clips with ffmpeg.

Tests that need ffmpeg are marked ``needs_ffmpeg`` and skip when it is missing.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

# A presenter line used by the Gemini presenter and cut-off tests.
LINE = "Every matrix can be unpacked into three simple moves. You'll see the stretch in a moment."


def ffmpeg_path():
    """The ffmpeg binary, or None when it is not installed."""
    from src.utils.ffmpeg_finder import get_ffmpeg

    path = get_ffmpeg()
    return path if shutil.which(path) or Path(path).is_file() else None


needs_ffmpeg = pytest.mark.skipif(ffmpeg_path() is None, reason="ffmpeg is not installed")


def talking_clip(path: Path, seconds: float = 1.0, freq: int = 440) -> Path:
    """A tiny talking-head stand-in: a test pattern with a tone."""
    subprocess.run([
        ffmpeg_path(), "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=25:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ], check=True, capture_output=True)
    return path


def padded_clip(path: Path, lead: float, speech: float, tail: float) -> Path:
    """Silence, a tone standing in for speech, silence (what Omni returns)."""
    total = lead + speech + tail
    subprocess.run([
        ffmpeg_path(), "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size=320x240:rate=25:duration={total}",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={speech}",
        "-filter_complex", f"[1:a]adelay={int(lead * 1000)}:all=1,apad=whole_dur={total}[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        "-t", str(total), str(path),
    ], check=True, capture_output=True)
    return path
