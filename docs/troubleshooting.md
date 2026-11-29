# Troubleshooting

Common failure modes and how to resolve them. Every run directory holds `pipeline.log` (a
readable log), `events.jsonl` (every event) and `report.html`; start there.

## Installation

### `ModuleNotFoundError: No module named 'src'`

Install the package in development mode from the project root:

```bash
pip install -e ".[dev]"
```

### `pangocairo` or `cairo` errors during `pip install manim`

Manim needs system C libraries. Install them first:

```bash
# Ubuntu/Debian
sudo apt-get install pkg-config libcairo2-dev libpango1.0-dev ffmpeg

# macOS
brew install cairo pango ffmpeg

# Windows: use conda
conda install -c conda-forge manim
```

### FFmpeg not found

`ffmpeg -version` must work in the same shell. The pipeline also looks in Manim's bundled
FFmpeg and common Windows install directories (`C:\ffmpeg\bin`, Chocolatey, Scoop).

### LaTeX errors while rendering a formula

Formulas need a LaTeX distribution (MiKTeX, MacTeX or TeX Live). On MiKTeX, allow it to
install missing packages on the fly, or run its package manager once with Manim's packages.

## During a run

### The run paused with `PAUSED_BUDGET`

A paid call would have passed `--max-cost`. Nothing is lost: resume with a higher ceiling,
which is the new total for the run, not an extra allowance.

```bash
pdf2manim resume RUN_DIR --max-cost 25
```

### Visual QA or repairs were skipped ("kept for the presenter")

The presenter's share of the budget is set aside when the run starts, and optional polish
cannot spend it. Late scenes then skip the frame-by-frame check. Raise `--max-cost`, lower
`--max-presenter-seconds`, or accept it: the scenes still render and pass the delivery checks.

### Narration is slow, or the log shows Gemini TTS rate limits

Gemini TTS allows few requests per minute (10 on Tier 1), and narration is one request per
beat. Every request waits for a slot; a rate-limited one waits the delay the API asks for.
Two runs at once share the quota, so give each half: `GEMINI_TTS_RPM=5`. On a higher tier,
set `GEMINI_TTS_RPM` to your quota.

### A stage failed with a timeout

A Gemini request with no answer after 15 minutes is abandoned rather than left to hang the
run. It counts as possibly billed and is not retried silently; `pdf2manim resume RUN_DIR`
continues from the last finished task.

### Interrupting and resuming

Press `Ctrl+C` once: running work is checkpointed and Manim children are stopped. `resume`
repeats no successful task and no paid response.

## Reading a "needs review" result

The video is delivered, but a check found something a viewer may notice. The summary lists
each line; the details are in:

| Where | What it means |
|---|---|
| `visual_review.json` | A visual defect (overlap, cut-off object, word in two colours) that repair and one redesign could not clear. Try `pdf2manim revise RUN_DIR --fix-visual SCENE=INSTRUCTION` or `pdf2manim retry-scenes RUN_DIR SCENE` |
| `delivery_report.json` | A clip failed sync, loudness, silence or clipped-speech checks. The scene id and time range are given |
| `presenter/render.json` (`problems`) | A planned presenter bridge did not reach the screen (budget, failure, title-card fallback, template text) |
| Summary line "Opening hook: ..." | The hook still has a sentence a first-time listener may not follow after its rewrites |
| Summary line "scene_XX: ... preview resolution" | Its full-quality render failed twice, so the scene shows its lower-resolution preview. `pdf2manim retry-scenes RUN_DIR scene_XX` renders it again |
| "N of M scenes used static source-page fallback" | No version of the scene rendered after repairs and a redesign. Retry it with `pdf2manim retry-scenes RUN_DIR scene_XX` |

## Render sandbox (`--render-sandbox docker`)

See [amd-deployment.md](amd-deployment.md#sandboxed-execution-of-generated-code) for what the
mode does.

- **"needs the docker CLI on PATH"**: install Docker and make sure the daemon is running (`docker version`).
- **`manim exit code 125 [sandbox: docker could not start the container ...]`**: usually the image isn't built locally. The sandbox never pulls (`--pull never`), so run `docker build -t pdf2manim:latest .` or pass `--sandbox-image`.
- **`manim exit code 137 [sandbox: render killed ...]`**: the scene hit the time limit or the 2 GB memory cap. Simplify the scene, or raise the limits in `RenderSandboxConfig`.
- **Permission denied writing `/work` on Linux**: the container user can't write the bind-mounted scratch dir. Run the pipeline as a regular (non-root) user so the container uses your uid:gid, or set `RenderSandboxConfig.user`.
- **A scene that reads files (`ImageMobject("...")`, `SVGMobject(...)`) fails only in docker mode**: expected. The container can only see that scene's scratch dir.

## Tests

### `.coverage` PermissionError

If pytest-cov cannot write `.coverage`, run with `python -m pytest --no-cov`.

### A test reaches a real provider

The default suite strips provider keys from every test (`tests/conftest.py`), so it never
makes a paid call. Only tests marked `live_api` keep keys, and they are excluded unless you
run `pytest -m live_api`.
