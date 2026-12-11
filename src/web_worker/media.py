"""Checks on the finished video, the 720p web copy and the poster frame."""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from src.pipeline_v2.media import inspect_av
from src.utils.ffmpeg_finder import get_ffmpeg

from . import process

WEB_COPY_TIMEOUT = 3 * 3600
POSTER_TIMEOUT = 300


class MediaError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    bytes: int
    seconds: float
    width: int
    height: int


def probe(path: Path) -> Optional[VideoInfo]:
    """VideoInfo when the file has a video and an audio stream and a duration above zero."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        info = inspect_av(path)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    # inspect_av's "valid" only means both streams exist.
    seconds = float(info.get("duration_seconds") or 0.0)
    if not info.get("valid") or not seconds > 0:
        return None
    video = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    return VideoInfo(bytes=path.stat().st_size, seconds=round(seconds, 3),
                     width=int(video.get("width") or 0), height=int(video.get("height") or 0))


def web_copy_command(source: Path, target: Path) -> list[str]:
    return [
        get_ffmpeg(), "-hide_banner", "-nostdin", "-nostats", "-v", "error", "-y",
        "-i", str(source), "-vf", "scale=-2:720,fps=30", "-c:v", "libx264", "-preset", "medium",
        "-crf", "26", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", "-f", "mp4", str(target),
    ]


def poster_command(source: Path, target: Path, at_seconds: float) -> list[str]:
    return [
        get_ffmpeg(), "-hide_banner", "-nostdin", "-nostats", "-v", "error", "-y",
        "-ss", f"{max(at_seconds, 0.0):.3f}", "-i", str(source), "-frames:v", "1",
        "-vf", "scale=-2:720", "-q:v", "3", "-f", "image2", str(target),
    ]


def run_polled(command: list[str], target: Path, log_path: Path, tick: Callable[[], None],
               timeout: float, poll_seconds: float = 0.5) -> None:
    """Run ffmpeg into a temporary file, calling ``tick`` while it works; replace ``target`` on success."""
    temporary = target.with_name(f"{target.stem}.tmp{target.suffix}")
    command = command[:-1] + [str(temporary)]
    deadline = time.monotonic() + timeout
    with open(log_path, "ab") as log:
        child = process.start(command, stdout=subprocess.DEVNULL, stderr=log)
        try:
            while child.poll() is None:
                if time.monotonic() > deadline:
                    raise MediaError(f"{target.name}: ffmpeg took longer than {timeout:.0f} s")
                tick()
                time.sleep(poll_seconds)
        except BaseException:
            process.kill_tree(child)
            temporary.unlink(missing_ok=True)
            raise
        finally:
            process.release(child)
    if child.returncode != 0 or not temporary.is_file():
        temporary.unlink(missing_ok=True)
        raise MediaError(f"{target.name}: ffmpeg exited with code {child.returncode}")
    os.replace(temporary, target)


def make_web_copy(final: Path, job_dir: Path, tick: Callable[[], None]) -> VideoInfo:
    target = job_dir / "web.mp4"
    run_polled(web_copy_command(final, target), target, job_dir / "ffmpeg.log", tick, WEB_COPY_TIMEOUT)
    info = probe(target)
    if info is None:
        raise MediaError("web.mp4 is not a playable video")
    return info


def make_poster(final: Path, seconds: float, job_dir: Path, tick: Callable[[], None]) -> Optional[Path]:
    """poster.jpg from the frame at 10% of the video, or None when ffmpeg can't make one."""
    target = job_dir / "poster.jpg"
    try:
        run_polled(poster_command(final, target, seconds * 0.10), target, job_dir / "ffmpeg.log",
                   tick, POSTER_TIMEOUT)
    except MediaError:
        return None
    return target if target.is_file() and target.stat().st_size > 0 else None
