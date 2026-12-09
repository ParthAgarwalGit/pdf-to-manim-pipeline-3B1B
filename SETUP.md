# Setup and Usage Guide

`pdf2manim` turns lecture notes (a PDF) into a narrated, animated explainer video: Manim
animations, Gemini narration and, optionally, an on-camera presenter between scenes. This
guide covers installing it, the keys it needs, making a video, and what to do with a run
afterwards.

## 1. Install

You need:

- **Python 3.10, 3.11 or 3.12**
- **FFmpeg** on your `PATH` (rendering, joining and audio checks)
- **A LaTeX distribution** for formulas: MiKTeX (Windows), MacTeX (macOS) or TeX Live (Linux)
- On Linux, Manim's system libraries: `sudo apt-get install pkg-config libcairo2-dev libpango1.0-dev ffmpeg`

```bash
pip install -e ".[dev]"
pdf2manim --help
```

## 2. API keys

Copy `keys.example.env` to `keys.env` (git-ignored) in the project root. The CLI loads it
automatically.

| Key | Needed for |
|---|---|
| `GEMINI_API_KEY` | Every paid stage: OCR of hard pages, lesson plan, narration and its review, Manim code generation and repair, the frame-by-frame visual check, narration audio (Gemini TTS) and the Gemini presenter |
| `GEMINI_TTS_RPM` | Optional. Gemini TTS requests per minute (default 10, the Tier 1 quota). Narration is one request per beat |
| `OPENAI_API_KEY` | Only `--tts-provider openai`, or `pdf2manim eval` runs that compare OpenAI models |
| `ANTHROPIC_API_KEY` | Only `pdf2manim eval` runs that compare Claude models |
| `DID_API_KEY` | Only `--presenter d-id` (a consented avatar of a real professor) |

Model ids live in `src/pipeline_v2/model_config.py`. Without a key each stage falls back to a
deterministic local stand-in (a rule-based lesson, scaffold code, silent timing audio), so the
whole flow still runs offline; `--strict-keys` turns a missing key into an error instead.

## 3. Make a video

```bash
pdf2manim convert notes.pdf --mode deep -q high --presenter gemini --approve-bridges
```

Pick the video with `--mode` (in a terminal without `--mode`, the CLI asks):

| Mode | Label | What you get |
|---|---|---|
| `brief` (default) | Brief concept visualizer | A short overview of the module: every main concept of the document, shown visually, without full derivations. Each scene takes what its idea needs. Budget $4, up to 12 scenes, up to 60 s of presenter. |
| `deep` | In-depth lecture | Up to about 25 minutes teaching the whole document to a new student: every important concept, the intuition behind each result, its derivation step by step, and worked examples of how to use it. Prerequisites get a sentence, not a scene. Budget $20, up to 24 scenes, up to 120 s of presenter. |

`--max-cost`, `--max-scenes` and `--max-presenter-seconds` override the mode's defaults.

Other useful options (see `pdf2manim convert --help` for all of them):

```bash
pdf2manim convert notes.pdf --dry-run              # plan and narrate only; no audio or rendering
pdf2manim convert notes.pdf --target-minutes 8     # set the narration length
pdf2manim convert notes.pdf --brief brief.txt      # a professor's free-text instructions
pdf2manim convert notes.pdf -q low --no-visual-qa  # a quick, cheap draft
pdf2manim convert notes.pdf --strict               # withhold the video if a required check fails
```

`--quality low|medium|high` sets the render resolution (480p15, 720p30, 1080p60).

## 4. The presenter

With `--presenter gemini` an on-camera lecturer appears between scenes: it says the opening
hook, and in an in-depth lecture it introduces each new chapter and each hard step (a
derivation, or a connection to earlier results) by linking it to what came before or saying
what the new idea is for. It speaks in the narration's voice and is a fictional person
described in words, labelled "AI-generated presenter".

- Bridges are proposed in `<run>/presenter/bridges.json` and rendered only once approved:
  pass `--approve-bridges`, or review them with `pdf2manim bridges RUN_DIR --approve all`
  (or `--approve bridge_003`, `--reject bridge_005`) and then `pdf2manim resume RUN_DIR`.
- When `--max-presenter-seconds` cannot fit every bridge, the opening, then chapter intros,
  then hard steps render first. Their cost is set aside when the run starts, so the optional
  visual checks can never spend the presenter's money, and a retake of one clip only spends
  what the bridges after it do not need.
- A bridge that cannot be rendered is listed in `presenter/render.json` and marks the run
  for review; an opening that fails becomes a title card read in the narration's voice.

`--presenter d-id` shows a consented avatar of a real professor instead. It needs a profile
with their signed consent and the vendor's identity verification (`--profile profile.json`),
a public HTTPS portrait (`--avatar-image-url`) and `DID_API_KEY`; the checks run before any
call is made.

## 5. After a run

Each run gets its own directory, `OUTPUT_DIR/<document>/<timestamp>/`:

| File | What it holds |
|---|---|
| `final.mp4` | The video |
| `report.html` | A readable report: scenes, checks, costs |
| `storyboard.md`, `storyboard.json` | The lesson plan and narration |
| `delivery_report.json` | Sync, loudness and clipped-speech checks for every clip |
| `visual_review.json` | Visual defects repair could not clear (only when there are some) |
| `presenter/` | Bridges, their render record and clips |
| `costs.json`, `pipeline.log`, `events.jsonl` | Spending, the log and every event |
| `run.db` | The checkpoint store that makes `resume` cheap |

```bash
pdf2manim status RUN_DIR                       # status and cost
pdf2manim report RUN_DIR                       # path to report.html
pdf2manim resume RUN_DIR [--max-cost 25]       # continue an interrupted or budget-paused run
pdf2manim retry-scenes RUN_DIR scene_04 scene_07
pdf2manim revise RUN_DIR --edit scene_03_b02="New narration for this beat" --dry-run
pdf2manim revise RUN_DIR --fix-visual scene_05="Move the label left of the curve"
```

`resume` repeats no successful work. `revise` rebuilds only the scenes an edit affects and
shows the cost first. A run that would pass its budget pauses instead of failing; resume it
with a higher `--max-cost`.

## 6. What the pipeline checks

A run is marked **needs review** (rather than silently shipping a flaw) when a check fails:

- **Script**: the opening hook is checked sentence by sentence for a first-time listener and
  rewritten (up to three times) until it follows; a hook that still does not follow is
  reported. The narration is reviewed for flow, undefined terms and voice.
- **Code**: generated Manim is statically checked for unsafe calls before it runs, and any
  formula colouring that picks characters by position is removed (TeX glyph counts drift
  from the source, so the colour would land on the wrong characters).
- **Render**: every preview is traced for text overlaps, objects leaving the frame and
  formula parts drawn in two colours, then watched frame by frame by a vision model;
  confirmed defects go to repair, then one redesign. A scene that does not render is
  repaired against each new error (a slow render names its slowest animation), then
  redesigned; a failed full-quality render is tried once more, then the scene uses its
  preview. A static page of the notes is the last resort.
- **Delivery**: every clip is checked for audio/video sync, loudness, long silences and
  speech that touches a clip's first or last frame; the final video for drift.
- **Presenter**: every planned bridge must reach the screen.

## 7. Render sandbox

Generated Manim code always runs in a scratch directory with secret-looking environment
variables removed. For full isolation, build the image and render in a networkless,
resource-limited container:

```bash
docker build -t pdf2manim:latest .
pdf2manim convert notes.pdf --render-sandbox docker
```

## 8. Tests

```bash
python -m pytest              # the hermetic suite: no keys, no network, no paid calls
python -m pytest -m live_api  # tests against real providers (needs keys, costs money)
ruff check src tests app.py
```

## 9. Project layout

```
src/
  cli.py              pdf2manim commands
  pipeline_v2/        the pipeline: planning, narration, code generation, rendering,
                      visual QA, presenter, delivery checks, run store and reports
  agents/             provider clients: Gemini presenter, D-ID, OpenAI TTS, brief reader
  prompts/            presenter bridge prompts and shared spoken-text cleanup
  manim_verifier/     static safety checks for generated Manim
  evaluation/         `pdf2manim eval`: frozen scene benchmarks for comparing models
  schemas/            professor directives and profiles
  utils/              media probing, render sandbox, frame analysis, helpers
tests/                the test suite
evals/benchmarks/     frozen evaluation cases
app.py                Gradio web demo (`pip install -e ".[demo]"`, then `python app.py`)
Dockerfile            image for the render sandbox and the demo
```

More: [README.md](README.md) for an overview, [docs/troubleshooting.md](docs/troubleshooting.md)
for common problems, [docs/amd-deployment.md](docs/amd-deployment.md) for running on AMD
Developer Cloud.
