"""Render a 3D object shot: Blender frames + Manim overlay, composited by ffmpeg."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .spec import EquationEvent, ShotSpec
from .timeline import compile_shot

HERE = Path(__file__).resolve().parent
RENDER_SCRIPT = HERE / "blender" / "render_shot.py"
OVERLAY_SCRIPT = HERE / "overlay_scene.py"
BLENDER_ENV = "PDF2MANIM_BLENDER"
DEFAULT_BLENDER = Path.home() / "Tools" / "blender" / "blender-4.5.17-windows-x64" / "blender.exe"


class ShotRenderError(RuntimeError):
    pass


@dataclass
class ShotResult:
    video: Path
    duration: float
    timings: dict = field(default_factory=dict)


def find_blender() -> Path | None:
    configured = os.environ.get(BLENDER_ENV)
    if configured and Path(configured).exists():
        return Path(configured)
    found = shutil.which("blender")
    if found:
        return Path(found)
    return DEFAULT_BLENDER if DEFAULT_BLENDER.exists() else None


def _run(command: list[str], log: Path, *, env: dict | None = None, timeout: float) -> None:
    with open(log, "w", encoding="utf-8", errors="replace") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env,
                                timeout=timeout, check=False)
    if result.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise ShotRenderError(f"{Path(command[0]).name} exited {result.returncode}:\n{tail}")


def _start(command: list[str], log: Path):
    handle = open(log, "w", encoding="utf-8", errors="replace")
    return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT), handle


def _finish(process, handle, log: Path, timeout: float) -> None:
    try:
        code = process.wait(timeout=max(1.0, timeout))
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        handle.close()
        raise ShotRenderError(f"{log.stem} timed out after {timeout:.0f}s") from None
    handle.close()
    if code != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise ShotRenderError(f"{log.stem} exited {code}:\n{tail}")


def check_equations(spec: ShotSpec, work_dir: Path) -> list[str]:
    """Equation LaTeX that does not compile, checked before the slow Blender render."""

    latex = [event.latex for event in spec.events if isinstance(event, EquationEvent)]
    if not latex:
        return []
    from manim import MathTex, tempconfig

    bad = []
    # A short temp root: run folders are deep, and Windows paths stop at 260 characters.
    with tempfile.TemporaryDirectory(prefix="tex_") as media:
        (Path(media) / "Tex").mkdir()
        with tempconfig({"media_dir": media, "tex_dir": str(Path(media) / "Tex"),
                         "verbosity": "ERROR"}):
            for text in latex:
                try:
                    MathTex(text)
                except Exception as exc:  # LaTeX errors surface as several exception types
                    bad.append(f"{text!r}: {str(exc)[:200]}")
    return bad


def render_object_shot(spec: ShotSpec, work_dir: Path, *, width: int = 1920, height: int = 1080,
                       samples: int = 16, output_fps: int | None = None,
                       blender: Path | None = None, timeout: float = 4 * 3600) -> ShotResult:
    """Render ``spec`` to ``work_dir/shot.mp4`` and return it with stage timings."""
    blender = blender or find_blender()
    if blender is None:
        raise ShotRenderError(f"Blender not found; set {BLENDER_ENV}")
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    bad = check_equations(spec, work_dir)
    if bad:
        raise ShotRenderError("equation LaTeX does not compile: " + "; ".join(bad))
    compiled = compile_shot(spec, width=width, height=height, samples=samples)
    shot_path = work_dir / "shot.json"
    plan_path = work_dir / "overlay_plan.json"
    shot_path.write_text(json.dumps(compiled.blender), encoding="utf-8")
    plan_path.write_text(json.dumps(compiled.overlay), encoding="utf-8")
    fps, frames = compiled.blender["fps"], compiled.blender["frames"]
    timings: dict = {}

    started = time.time()
    blender_dir = work_dir / "blender"
    frames_dir = blender_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    anchors = blender_dir / "anchors.json"
    anchors.unlink(missing_ok=True)
    blender_log = work_dir / "blender.log"
    process, handle = _start([str(blender), "-b", "--factory-startup", "-P", str(RENDER_SCRIPT),
                              "--", str(shot_path), str(blender_dir)], blender_log)
    overlay = work_dir / "overlay.mov"
    try:
        # Blender writes the anchors in its first seconds, then spends the rest
        # on frames (GPU); the overlay (one CPU core) renders alongside it.
        while (compiled.anchors and not anchors.exists() and process.poll() is None
               and time.time() - started < timeout):
            time.sleep(0.5)
        if compiled.anchors and not anchors.exists():
            _finish(process, handle, blender_log, timeout - (time.time() - started))
            raise ShotRenderError("Blender wrote no anchors.json")
        overlay_started = time.time()
        env = dict(os.environ, PDF2MANIM_OVERLAY_PLAN=str(plan_path),
                   PDF2MANIM_OVERLAY_ANCHORS=str(anchors))
        # Manim nests its partial movies five folders deep: under a run folder
        # that passed Windows' 260-character limit, so it renders in a short temp root.
        with tempfile.TemporaryDirectory(prefix="ov_") as media:
            _run([sys.executable, "-m", "manim", "render", "-t", "--format", "mov",
                  "-r", f"{width},{height}", "--fps", str(fps), "--media_dir", media,
                  "--disable_caching", "-o", "overlay", str(OVERLAY_SCRIPT), "ShotOverlay"],
                 work_dir / "overlay.log", env=env, timeout=timeout)
            overlays = sorted(Path(media).rglob("overlay.mov"))
            if not overlays:
                raise ShotRenderError("overlay render produced no overlay.mov")
            shutil.move(str(overlays[-1]), overlay)
        timings["overlay_s"] = round(time.time() - overlay_started, 1)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        handle.close()
        raise
    _finish(process, handle, blender_log, timeout - (time.time() - started))
    timings["blender_s"] = round(time.time() - started, 1)
    timing_file = blender_dir / "blender_timing.json"
    if timing_file.exists():
        timings["blender"] = json.loads(timing_file.read_text(encoding="utf-8"))

    started = time.time()
    video = work_dir / "shot.mp4"
    duration = frames / fps
    out_fps = output_fps or fps
    graph = (f"color=c=black:s={width}x{height}:r={fps}:d={duration:.3f}[bg];"
             f"[bg][0:v]overlay=format=auto:shortest=1[lit];"
             f"[lit][1:v]overlay=format=auto:eof_action=pass,fps={out_fps},format=yuv420p[v]")
    _run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", "1",
          "-i", str(frames_dir / "f_%04d.png"), "-i", str(overlay),
          "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-crf", "18",
          "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)],
         work_dir / "ffmpeg.log", timeout=timeout)
    timings["composite_s"] = round(time.time() - started, 1)
    return ShotResult(video=video, duration=duration, timings=timings)


def render_stills(spec: ShotSpec, work_dir: Path, frames: list[int], *, width: int = 1920,
                  height: int = 1080, samples: int = 16, blender: Path | None = None) -> list[Path]:
    """Look-dev: render chosen frames (1-based) without the overlay, composited on black."""
    blender = blender or find_blender()
    if blender is None:
        raise ShotRenderError(f"Blender not found; set {BLENDER_ENV}")
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    compiled = compile_shot(spec, width=width, height=height, samples=samples)
    shot_path = work_dir / "shot.json"
    shot_path.write_text(json.dumps(compiled.blender), encoding="utf-8")
    stills = []
    for frame in frames:
        _run([str(blender), "-b", "--factory-startup", "-P", str(RENDER_SCRIPT), "--",
              str(shot_path), str(work_dir), "--still", str(frame)],
             work_dir / f"blender_{frame}.log", timeout=1800)
        out = work_dir / f"still_{frame:04d}_on_black.png"
        _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
              f"color=c=black:s={width}x{height}", "-i", str(work_dir / f"still_{frame:04d}.png"),
              "-filter_complex", "[0][1]overlay=format=auto", "-frames:v", "1", str(out)],
             work_dir / "ffmpeg_still.log", timeout=120)
        stills.append(out)
    return stills


def main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Render a 3D object shot from a ShotSpec JSON")
    parser.add_argument("spec")
    parser.add_argument("work_dir")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--fps", type=int, default=None, help="output frame rate")
    parser.add_argument("--stills", default="", help="comma-separated frames for look-dev")
    args = parser.parse_args(argv)
    spec = ShotSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    if args.stills:
        frames = [int(f) for f in args.stills.split(",")]
        for path in render_stills(spec, Path(args.work_dir), frames, width=args.width,
                                  height=args.height, samples=args.samples):
            print(path)
        return 0
    result = render_object_shot(spec, Path(args.work_dir), width=args.width, height=args.height,
                                samples=args.samples, output_fps=args.fps)
    print(json.dumps({"video": str(result.video), "duration": result.duration,
                      "timings": result.timings}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
