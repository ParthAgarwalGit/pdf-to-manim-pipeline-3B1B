"""Audio/video composition, fallback clips, concatenation, and final A/V checks."""

from __future__ import annotations

import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf

from src.utils import media_probe
from src.utils.ffmpeg_finder import get_ffmpeg, get_ffprobe


# Delivery loudness (EBU R128 speech convention) and one sample rate everywhere.
NARRATION_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"
NARRATION_TARGET_LUFS = -16.0
# Sample-peak ceiling of the limiter in speech_level_filter (-2 dBFS), a
# little under the -1.5 dBTP delivery limit to leave room for true peaks.
SPEECH_LIMIT = 0.794
SPEECH_MAX_GAIN_DB = 20.0
NARRATION_CLIP_TOLERANCE_SECONDS = 0.05
_AUDIO_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
_VIDEO_ARGS = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
# Windows caps a command line near 32k characters; long graphs go to a file.
_INLINE_FILTER_LIMIT = 6000
# The join's time limit catches a hung ffmpeg; it must not cap a long video.
# Re-encoding 26 minutes of 1080p60 on a power-throttled, shared machine ran
# at 0.45x real time (Dec 2026), so the limit grows with the joined length.
JOIN_TIMEOUT_FLOOR_SECONDS = 900
JOIN_SECONDS_PER_VIDEO_SECOND = 4.0

# How ffmpeg, Manim's LaTeX step and Python report that the machine ran out of
# memory. Such a failure says nothing about the command or the scene code. On
# 24 Nov 2026 Windows ran short of virtual memory for about half an hour while
# a deep lecture rendered: LaTeX died without a log, Manim raised MemoryError,
# x264 failed to malloc, and eight of 14 scenes lost their animation. The same
# code had rendered minutes earlier.
RESOURCE_FAILURE_MARKERS = (
    "malloc of size",  # x264 and ffmpeg allocators
    "cannot allocate memory",  # ENOMEM
    "out of memory",
    "memoryerror",  # Python, inside Manim
    "unable to allocate",  # numpy's MemoryError message
    "paging file is too small",  # Windows ERROR_COMMITMENT_LIMIT
    "failed but did not produce a log file",  # Manim: LaTeX died before writing a log
)
# Waits before running again a command that failed for want of memory.
RESOURCE_RETRY_PAUSES = (20.0, 60.0)
_ERROR_LINE = re.compile(r"error|failed|cannot|unable|invalid", re.IGNORECASE)


def resource_exhausted(output: str) -> bool:
    """True when a command's output shows it ran out of memory."""
    text = (output or "").lower()
    return any(marker in text for marker in RESOURCE_FAILURE_MARKERS)


def _pause(seconds: float) -> None:
    time.sleep(seconds)


def speech_level_filter(source: Path) -> str:
    """Audio filter that brings a short speech clip to the narration loudness.

    One-pass loudnorm falls back to dynamic mode whenever reaching the target
    would push a peak over the limit, and on a clip of a few seconds that mode
    stops 1.5-2 LU short: presenter bridges came out near -17.8 LUFS and were
    flagged, and the delivery gate's linear re-normalisation fails the same
    way. Instead the clip is measured once and lifted by the missing gain,
    with a limiter catching the few peaks the gain pushes too high. Falls
    back to ``NARRATION_FILTER`` when the clip cannot be measured.
    """
    measured = media_probe.measure_loudness(str(source))
    if measured is None or not math.isfinite(measured.integrated):
        return NARRATION_FILTER
    gain = max(-SPEECH_MAX_GAIN_DB, min(SPEECH_MAX_GAIN_DB, NARRATION_TARGET_LUFS - measured.integrated))
    return (
        f"volume={gain:.2f}dB,"
        f"alimiter=limit={SPEECH_LIMIT}:level=disabled:attack=5:release=50,"
        "aresample=48000"
    )


def compose_scene(
    video: Path, audio: Path, output: Path, *, copy_video: bool = False, timeout: float = 300,
) -> Path:
    """Merge a render with its narration without ever clipping the narration.

    Narration longer than the animation holds the last frame; an animation
    longer than the narration gets trailing silence instead of being cut.
    ``copy_video`` keeps an already-encoded picture as it is when no frame has
    to be held (a 3D shot is cut to its narration's length): a second encode
    of a long 1080p shot outran the timeout on a busy machine.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    video_seconds = _stream_seconds(video, "video")
    audio_seconds = _stream_seconds(audio, "audio")
    video_filter: Optional[str] = None
    audio_filter = NARRATION_FILTER
    if video_seconds is not None and audio_seconds is not None:
        gap = audio_seconds - video_seconds
        if gap > NARRATION_CLIP_TOLERANCE_SECONDS:
            video_filter = f"tpad=stop_mode=clone:stop_duration={gap:.3f}"
        elif gap < 0:
            audio_filter += f",apad=whole_dur={video_seconds:.3f}"
    # Unknown durations: no filter and no -shortest, so the longer stream wins.
    video_args = ["-c:v", "copy"] if copy_video and not video_filter else _VIDEO_ARGS
    command = [
        get_ffmpeg(), "-y", "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        *(["-vf", video_filter] if video_filter else []),
        "-af", audio_filter, *video_args, *_AUDIO_ARGS, str(output),
    ]
    _run(command, timeout, "scene composition")
    return output.resolve()


def source_page_fallback(
    pdf_path: Path,
    page_number: int,
    audio_path: Path,
    output_path: Path,
) -> Path:
    image_path = output_path.with_suffix(".png")
    with pymupdf.open(pdf_path) as document:
        page = document[max(0, min(len(document) - 1, page_number - 1))]
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.8, 1.8), alpha=False)
        pixmap.save(str(image_path))
    with Image.open(image_path) as source_image:
        image = source_image.convert("RGB")
        draw = ImageDraw.Draw(image)
        banner_height = max(40, image.height // 18)
        draw.rectangle((0, 0, image.width, banner_height), fill=(20, 20, 20))
        font = ImageFont.load_default(size=max(18, banner_height // 2))
        draw.text(
            (16, banner_height // 2),
            f"SOURCE PAGE FALLBACK - PAGE {page_number}",
            fill=(255, 220, 70),
            font=font,
            anchor="lm",
        )
        image.save(image_path)
    duration = _duration_seconds(audio_path)
    command = [
        get_ffmpeg(), "-y", "-loop", "1", "-i", str(image_path), "-i", str(audio_path),
        "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p",
        "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac", "-b:a", "192k",
        "-t", f"{duration:.3f}", "-shortest", str(output_path),
    ]
    _run(command, 300, "source-page fallback")
    return output_path.resolve()


def concatenate(
    videos: list[Path],
    output: Path,
    *,
    fades: Optional[list[tuple[float, float]]] = None,
) -> Path:
    """Join clips into one uniform file, whatever each clip's own format is.

    Every clip is scaled and padded to the most common frame size and rate
    and resampled to 48 kHz stereo (silence when it has no audio track), so
    a 1080p fallback page or a silent clip cannot corrupt the joined video.
    ``fades`` gives each clip a (fade-in, fade-out) through black in seconds;
    only the picture fades, the audio is untouched.
    """
    if not videos:
        raise RuntimeError("No scene videos are available for final composition")
    output.parent.mkdir(parents=True, exist_ok=True)
    infos = [media_probe.probe(str(path)) for path in videos]
    if any(info is None or info.video is None for info in infos):
        # Formats unknown: join as before and let ffmpeg report a bad clip.
        return _concatenate_demuxer(videos, output)

    width, height, fps = Counter(
        (info.video.width, info.video.height, info.video.fps) for info in infos
    ).most_common(1)[0][0]
    width, height = _even(width or 1280), _even(height or 720)
    rate = f"{fps or 30.0:g}"
    chains: list[str] = []
    joined_seconds = 0.0
    for index, info in enumerate(infos):
        video_seconds = info.video.duration or info.duration or 0.0
        audio_seconds = (info.audio.duration or 0.0) if info.audio is not None else 0.0
        joined_seconds += max(video_seconds, audio_seconds)
        # The concat filter gives each segment the longer of its two streams;
        # a picture shorter than its sound would leave a timestamp gap and make
        # the joined file variable-rate. Hold the last frame for the difference.
        hold = audio_seconds - video_seconds
        hold_filter = f"tpad=stop_mode=clone:stop_duration={hold:.3f}," if hold > 0.01 else ""
        fade = _fade_filters(
            fades[index] if fades and index < len(fades) else (0.0, 0.0),
            max(video_seconds, audio_seconds) or info.duration,
        )
        chains.append(
            f"[{index}:v:0]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,fps={rate},setsar=1,"
            f"{hold_filter}{fade}format=yuv420p[v{index}]"
        )
        if info.audio is not None:
            # And the reverse: silence under a picture that outlasts its sound.
            pad_filter = (
                f",apad=whole_dur={video_seconds:.3f}" if video_seconds - audio_seconds > 0.01 else ""
            )
            chains.append(
                f"[{index}:a:0]aformat=sample_rates=48000:channel_layouts=stereo{pad_filter}[a{index}]"
            )
        else:
            seconds = info.video.duration or info.duration or 0.0
            chains.append(
                f"anullsrc=r=48000:cl=stereo,atrim=duration={max(seconds, 0.05):.3f}[a{index}]"
            )
    pads = "".join(f"[v{index}][a{index}]" for index in range(len(videos)))
    graph = ";".join(chains) + f";{pads}concat=n={len(videos)}:v=1:a=1[v][a]"

    inputs = [arg for path in videos for arg in ("-i", str(path))]
    encode = [
        "-map", "[v]", "-map", "[a]", "-r", rate, *_VIDEO_ARGS, *_AUDIO_ARGS,
        "-movflags", "+faststart", str(output),
    ]
    timeout = max(
        JOIN_TIMEOUT_FLOOR_SECONDS, math.ceil(joined_seconds * JOIN_SECONDS_PER_VIDEO_SECOND)
    )
    if len(graph) <= _INLINE_FILTER_LIMIT:
        _run([get_ffmpeg(), "-y", *inputs, "-filter_complex", graph, *encode], timeout, "final concatenation")
        return output.resolve()
    script = output.parent / "concat_filter.txt"
    script.write_text(graph, encoding="utf-8")
    try:
        _run(
            [get_ffmpeg(), "-y", *inputs, "-/filter_complex", str(script), *encode],
            timeout, "final concatenation",
        )
    except RuntimeError as exc:
        # ffmpeg before 7 has no "-/option" file syntax, only the script
        # option that newer builds removed. Any other failure is real.
        if "Unrecognized option" not in str(exc):
            raise
        _run(
            [get_ffmpeg(), "-y", *inputs, "-filter_complex_script", str(script), *encode],
            timeout, "final concatenation",
        )
    return output.resolve()


def _fade_filters(fade: tuple[float, float], seconds: Optional[float]) -> str:
    """Video fade-in/out filters (each ending in a comma), or "" for none."""
    fade_in, fade_out = fade
    parts = []
    if fade_in > 0:
        parts.append(f"fade=t=in:st=0:d={fade_in:.3f},")
    if fade_out > 0 and seconds and seconds > fade_out:
        parts.append(f"fade=t=out:st={seconds - fade_out:.3f}:d={fade_out:.3f},")
    return "".join(parts)


def _concatenate_demuxer(videos: list[Path], output: Path) -> Path:
    list_path = output.parent / "concat.txt"
    lines = [f"file '{str(path.resolve()).replace(chr(39), chr(39) * 2)}'" for path in videos]
    list_path.write_text("\n".join(lines), encoding="utf-8")
    command = [
        get_ffmpeg(), "-y", "-f", "concat", "-safe", "0", "-i", str(list_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k", "-pix_fmt", "yuv420p", str(output),
    ]
    _run(command, 900, "final concatenation")
    return output.resolve()


def inspect_av(path: Path) -> dict:
    command = [
        get_ffprobe(), "-v", "quiet", "-print_format", "json", "-show_streams",
        "-show_format", str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        return {"valid": False, "error": result.stderr[-800:], "video": False, "audio": False}
    payload = json.loads(result.stdout or "{}")
    kinds = {stream.get("codec_type") for stream in payload.get("streams", [])}
    return {
        "valid": "video" in kinds and "audio" in kinds,
        "video": "video" in kinds,
        "audio": "audio" in kinds,
        "duration_seconds": float(payload.get("format", {}).get("duration") or 0.0),
        "streams": payload.get("streams", []),
    }


def _run(command: list[str], timeout: int, label: str) -> None:
    """Run an ffmpeg command; one that ran out of memory waits and runs again."""
    pauses = list(RESOURCE_RETRY_PAUSES)
    while True:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        if result.returncode == 0:
            return
        output = result.stderr or result.stdout or ""
        if not pauses or not resource_exhausted(output):
            raise RuntimeError(f"{label} failed: {_failure_detail(output)}")
        _pause(pauses.pop(0))


def _failure_detail(output: str, limit: int = 1600) -> str:
    """The end of a command's output, led by any error lines cut from it.

    ffmpeg prints its encoder statistics after the error, so the last 1600
    characters alone can hold no cause at all (two failed source-page encodes
    on 24 Nov 2026 showed only x264 statistics).
    """
    tail = output[-limit:]
    errors = [
        line.strip() for line in output.splitlines()
        if _ERROR_LINE.search(line) and line.strip() not in tail
    ]
    if not errors:
        return tail
    return "\n".join(errors[-8:]) + "\n...\n" + tail


def _stream_seconds(path: Path, kind: str) -> Optional[float]:
    info = media_probe.probe(str(path))
    if info is None:
        return None
    stream = info.video if kind == "video" else info.audio
    seconds = (stream.duration if stream else None) or info.duration
    return seconds if seconds and seconds > 0 else None


def _even(value: int) -> int:
    return value - value % 2


def _duration_seconds(path: Path) -> float:
    result = subprocess.run(
        [
            get_ffprobe(), "-v", "quiet", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not determine narration duration: {result.stderr[-800:]}") from exc
    if result.returncode != 0 or duration <= 0:
        raise RuntimeError(f"Could not determine narration duration: {result.stderr[-800:]}")
    return duration
