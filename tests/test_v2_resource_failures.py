"""A render or an encode that ran out of memory waits and runs again.

On 24 Nov 2026 Windows ran short of virtual memory for about half an hour
while the logistic-regression deep lecture rendered (System event 2004 at
18:07, 18:13 and 18:31 IST). Eight of its 14 scenes lost their animation:
five full-quality renders died in LaTeX ("latex failed but did not produce a
log file"), one raised MemoryError, a repaired preview hung after a
MemoryError, and four ffmpeg encodes failed (x264 could not malloc), which
left four scenes out of the video entirely. The same code had rendered as a
preview minutes earlier. Hermetic: no Manim, LaTeX or ffmpeg runs.
"""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.pipeline_v2 import media, rendering
from src.pipeline_v2.rendering import TrackedManimRenderer
from src.utils import render_sandbox
from tests.test_v2_sandbox import CODE, _option, _scene_and_contract

# Console lines from that run's scenes/*/final-render/render_stderr.txt and pipeline.log.
LATEX_NO_LOG = (
    "Sorry, but latex did not succeed.\n"
    "RuntimeError: latex failed but did not produce a log file. Check your LaTeX \ninstallation."
)
NUMPY_OOM = (
    "MemoryError: Unable to allocate 7.91 MiB for an array with shape (1080, 1920, \n"
    "4) and data type uint8"
)
X264_OOM = "x264 [error]: malloc of size 7088704 failed"
CODE_BUG = "NameError: name 'axes' is not defined"
STATS = "\n".join(
    f"[libx264 @ 000001f074b9e280] frame P:{index}   Avg QP: 4.18  size:    99"
    for index in range(40)
) + "\nConversion failed!"


# ── Manim renders ────────────────────────────────────────────────────────

class Take:
    """How one Manim process ends: its exit code and console, or a hang."""

    def __init__(self, returncode: int = 0, stderr: str = "", *, hang: bool = False):
        self.returncode, self.stderr, self.hang = returncode, stderr, hang


class Process:
    """Stands in for ``subprocess.Popen``; a clean exit leaves the scene's video."""

    pid = 424243

    def __init__(self, argv, kwargs, take: Take):
        self.args, self.kwargs, self.take = argv, kwargs, take
        self.returncode = None

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        if self.take.hang:
            raise subprocess.TimeoutExpired(self.args, timeout, output="", stderr=self.take.stderr)
        self.returncode = self.take.returncode
        if self.returncode == 0:
            video = Path(_option(self.args, "--media_dir")) / "videos" / "scene" / "480p15"
            video.mkdir(parents=True)
            (video / "Demo.mp4").write_bytes(b"fake video")
        return "", self.take.stderr

    def kill(self):
        self.returncode = -9


@pytest.fixture
def manim(monkeypatch):
    state = SimpleNamespace(takes=[], started=[], pauses=[])

    def popen(argv, **kwargs):
        process = Process(list(argv), kwargs, state.takes.pop(0))
        state.started.append(process)
        return process

    monkeypatch.setattr(render_sandbox.subprocess, "Popen", popen)
    monkeypatch.setattr(
        render_sandbox.subprocess, "run",
        lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, "", ""),
    )
    monkeypatch.setattr(render_sandbox, "kill_process_tree", lambda process: process.kill())
    monkeypatch.setattr(render_sandbox.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(rendering, "probe_duration", lambda path: 1.0)
    monkeypatch.setattr(rendering, "extract_frames", lambda *args: [])
    monkeypatch.setattr(rendering, "analyze_trace", lambda *args, **kwargs: [])
    # raising=False: with the fix set aside these tests fail on behaviour.
    monkeypatch.setattr(rendering, "_pause", state.pauses.append, raising=False)
    return state


def _render(tmp_path):
    scene, contract = _scene_and_contract()
    return TrackedManimRenderer().render(
        CODE, contract, scene, tmp_path / "attempt", timeout_seconds=30,
    )


def _codes(outcome) -> set[str]:
    return {item.code for item in outcome.findings}


@pytest.mark.parametrize("console", [LATEX_NO_LOG, NUMPY_OOM], ids=["latex-no-log", "memory-error"])
def test_a_render_that_ran_out_of_memory_renders_again(tmp_path, manim, console):
    manim.takes += [Take(1, console), Take(0)]
    outcome = _render(tmp_path)

    assert outcome.render_success, outcome.error
    assert len(manim.started) == 2 and len(manim.pauses) == 1
    assert not _codes(outcome) & {"MANIM_RENDER_FAILED", "RENDER_TIMEOUT"}
    evidence = tmp_path / "attempt" / "render_stderr-out-of-memory-1.txt"
    assert console in evidence.read_text(encoding="utf-8")


def test_a_render_that_hung_after_a_memory_error_renders_again(tmp_path, manim):
    # scene_04's repaired preview printed MemoryError and then ran into its
    # 240 s timeout; the repair was rejected and the scene got a static page.
    manim.takes += [Take(stderr=NUMPY_OOM, hang=True), Take(0)]
    outcome = _render(tmp_path)

    assert outcome.render_success, outcome.error
    assert len(manim.started) == 2


def test_a_render_that_hangs_twice_is_not_rendered_a_third_time(tmp_path, manim):
    # Each hang costs the whole timeout (20 minutes for a full render).
    manim.takes += [Take(stderr=NUMPY_OOM, hang=True)] * 2 + [Take(0)]
    outcome = _render(tmp_path)

    assert not outcome.render_success and "RENDER_TIMEOUT" in _codes(outcome)
    assert len(manim.started) == 2


def test_memory_failures_stop_after_the_last_pause(tmp_path, manim, monkeypatch):
    monkeypatch.setattr(rendering, "RESOURCE_RETRY_PAUSES", (1.0, 2.0), raising=False)
    manim.takes += [Take(1, LATEX_NO_LOG)] * 3 + [Take(0)]
    outcome = _render(tmp_path)

    assert not outcome.render_success and "MANIM_RENDER_FAILED" in _codes(outcome)
    assert len(manim.started) == 3 and manim.pauses == [1.0, 2.0]
    assert outcome.error.startswith("Manim exited with 1:")


def test_a_run_stopped_during_the_wait_starts_no_new_render(tmp_path, manim, monkeypatch):
    renderer = TrackedManimRenderer()
    monkeypatch.setattr(rendering, "_pause", lambda seconds: renderer.terminate_all(), raising=False)
    manim.takes += [Take(1, NUMPY_OOM), Take(0)]
    scene, contract = _scene_and_contract()
    with pytest.raises(rendering.RenderInterrupted):
        renderer.render(CODE, contract, scene, tmp_path / "attempt", timeout_seconds=30)

    assert len(manim.started) == 1


@pytest.mark.parametrize("console", [CODE_BUG, "render failed"])
def test_a_failure_in_the_scene_code_is_not_rendered_again(tmp_path, manim, console):
    manim.takes += [Take(1, console), Take(0)]
    outcome = _render(tmp_path)

    assert not outcome.render_success and "MANIM_RENDER_FAILED" in _codes(outcome)
    assert len(manim.started) == 1 and manim.pauses == []


# ── ffmpeg encodes ───────────────────────────────────────────────────────

def _ffmpeg(monkeypatch, *results):
    state = SimpleNamespace(calls=[], pauses=[], results=list(results))

    def run(command, **_kwargs):
        state.calls.append(command)
        return state.results.pop(0)

    monkeypatch.setattr(media.subprocess, "run", run)
    monkeypatch.setattr(media, "_pause", state.pauses.append, raising=False)
    return state


def _exit(returncode: int, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(["ffmpeg"], returncode, "", stderr)


def test_an_encode_that_ran_out_of_memory_runs_again(monkeypatch):
    # scene_03's source page and scene_09's composition failed this way, and
    # both scenes were left out of the final video.
    ffmpeg = _ffmpeg(monkeypatch, _exit(1, f"{X264_OOM}\n{STATS}"), _exit(0))
    media._run(["ffmpeg", "-i", "page.png"], 30, "source-page fallback")

    assert len(ffmpeg.calls) == 2 and len(ffmpeg.pauses) == 1


def test_an_encode_that_keeps_running_out_of_memory_gives_up(monkeypatch):
    ffmpeg = _ffmpeg(monkeypatch, *[_exit(1, X264_OOM)] * 4)
    with pytest.raises(RuntimeError, match="malloc of size"):
        media._run(["ffmpeg"], 30, "scene composition")

    assert len(ffmpeg.calls) == len(media.RESOURCE_RETRY_PAUSES) + 1


def test_an_encode_that_fails_for_another_reason_is_not_run_again(monkeypatch):
    ffmpeg = _ffmpeg(monkeypatch, _exit(1, "page.png: Invalid data found when processing input"), _exit(0))
    with pytest.raises(RuntimeError, match="Invalid data found"):
        media._run(["ffmpeg"], 30, "source-page fallback")

    assert len(ffmpeg.calls) == 1 and ffmpeg.pauses == []


def test_the_error_keeps_the_cause_that_the_statistics_pushed_out(monkeypatch):
    # scene_05 and scene_11: the last 1600 characters were x264 statistics.
    cause = "[aac @ 000001f074c34d80] Error submitting a packet to the muxer: Invalid argument"
    _ffmpeg(monkeypatch, _exit(1, f"{cause}\n{STATS}"))
    with pytest.raises(RuntimeError) as error:
        media._run(["ffmpeg"], 30, "source-page fallback")

    assert cause in str(error.value)
    assert str(error.value).endswith("Conversion failed!")


# ── the final join of a long lecture ────────────────────────────────────

def _clip(seconds: float):
    from src.utils.media_probe import MediaInfo, StreamInfo

    return MediaInfo(
        duration=seconds,
        video=StreamInfo(codec="h264", duration=seconds, width=1920, height=1080, fps=60.0,
                         pix_fmt="yuv420p"),
        audio=StreamInfo(codec="aac", duration=seconds, sample_rate=48000, channels=2),
    )


def _join_timeout(monkeypatch, tmp_path, seconds: list[float]) -> int:
    clips = {f"clip_{index:02d}.mp4": _clip(value) for index, value in enumerate(seconds)}
    monkeypatch.setattr(media.media_probe, "probe", lambda path: clips.get(Path(path).name))
    timeouts: list[int] = []
    monkeypatch.setattr(media, "_run", lambda command, timeout, label: timeouts.append(timeout))
    media.concatenate([tmp_path / name for name in clips], tmp_path / "final.mp4")
    return timeouts[0]


def test_a_long_lecture_has_time_to_join_on_a_slow_machine(monkeypatch, tmp_path):
    # Retrying the eight scenes on 10 Dec 2026 gave 21 clips of 1080p60, about
    # 26 minutes. ffmpeg joined them at 0.45x real time (the power plan held
    # the CPU at 60%), so the fixed 900 s limit killed the join at 6 minutes in.
    seconds = [74.6] * 21
    timeout = _join_timeout(monkeypatch, tmp_path, seconds)

    assert timeout > sum(seconds) / 0.45


def test_a_short_video_keeps_the_hang_guard(monkeypatch, tmp_path):
    assert _join_timeout(monkeypatch, tmp_path, [12.0, 30.0]) == 900
