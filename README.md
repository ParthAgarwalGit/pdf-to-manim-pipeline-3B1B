# PDF-to-Manim

`pdf2manim` turns lecture notes (a PDF) into a source-grounded, narrated Manim video, in one
of two forms: a **brief concept visualizer** (about five minutes, every main idea shown
visually) or an **in-depth lecture** (up to about 25 minutes, derivations and worked examples
included). An optional on-camera presenter opens the video and introduces each new chapter
and hard step.

It plans the lesson around narration, lets Gemini write ordinary Manim from a compact creative
brief, injects tracking and measured-audio timing locally, verifies every preview with traced
diagnostics and a frame-by-frame visual check, repairs what it finds, and only then renders
the final video. Setup and day-to-day use are in [SETUP.md](SETUP.md).

## Pipeline

```text
PDF
  -> local grounded extraction; vision OCR only for low-confidence pages
  -> lesson plan: central question, hook, running example, scenes (and chapters in deep mode)
  -> hook check and rewrite; continuous narration; script review and targeted beat fixes
  -> presenter bridges written and planned (optional), with their budget set aside
  -> measured TTS timing, one request per beat
  -> compact per-scene creative brief -> raw Manim generation
  -> local tracking registration + beat retiming + glyph-colour guard
  -> AST safety gate + tracked 480p15 preview
  -> deterministic diagnostics + frame-by-frame visual QA -> repair, then one redesign
  -> high-quality scene renders, each looked at once more
  -> presenter clips, audio composition, ordered concatenation
  -> delivery checks: sync, loudness, silences, clipped speech, missing presenter clips
```

V2 does not use SceneIR or MCP internally. Gemini writes a normal `Scene`; a local AST pass changes it to a thin `TrackedScene`, registers assigned mobjects, preserves variable names for diagnostics, and retimes marked sections to narration beats. Tracking rules, region schemas, and verifier internals are not included in the model prompt.

## Creative Generation

The code-generation prompt is intentionally close to the successful raw-Manim benchmark. It contains only the lesson brief, narration, measured duration, semantic beats, source-grounded facts, and a few optional visual ingredients. Gemini can use the full approved Manim API and is encouraged to develop one visual explanation rather than produce text-heavy slides.

The only model-visible timing requirement is:

```python
self.next_section("scene_001_beat_01")
```

The model identifies where each semantic beat begins but does not calculate seconds. After generation, local instrumentation:

- adds the trusted `TrackedScene` import and base class;
- registers assigned Manim mobjects without model-written calls;
- retains names such as `triangle`, `equation`, and `point_label` in diagnostics;
- scales each section's `play()` and `wait()` durations to the measured audio beat;
- accounts for literal `for ... in range(...)` animation loops;
- leaves geometry, transformations, visual metaphors, and composition under Gemini's control.

A small deterministic visual contract is still written to each run for local fallback rendering and report compatibility. It is no longer produced by a paid visual-planning call and is not a mandatory vocabulary for Gemini.

## Verification

Generated Python is never executed before AST validation. The gate checks imports, dangerous calls, exactly one scene, a `construct()` method, script size, suspicious coordinates, and unsupported LaTeX. Generated scenes do not fail static validation for missing artifact-registration, layout-template, or region-placement calls because those are no longer model responsibilities.

During preview rendering, `TrackedScene` records stable state after `play()`, `wait()`, `add()`, and `remove()`, plus 25/50/75 percent samples inside each animation. Registered groups retain useful generated names while visible children receive deterministic leaf IDs. The creative-mode verifier detects:

- off-screen objects and clipped text
- text-text and text-geometry overlap
- unreadably small text
- excessive active visual density
- empty or static intervals
- raw scene coordinates when axes exist
- narration/video duration mismatch

Overlap detection first measures the intersection as a fraction of the smaller leaf object's bounds. Text-related candidates are then rendered separately into small alpha masks, and occupied-pixel intersection confirms whether visible marks actually collide. Text-text collisions become warnings or errors according to severity, while geometry-geometry intersections remain allowed. Tiny-text warnings use rendered relative height rather than nominal Manim `font_size`. The HTML report shows the timestamp, generated object names, exact leaf IDs, measured ratios, and evidence frame for every finding.

Because verification uses traced leaf bounds, putting several elements in a `VGroup` does not conceal a bad internal layout. The trace also records any formula part whose glyphs are drawn in more than one colour (a colouring that picked characters by position and landed on the wrong ones) as a `FORMULA_SPLIT_COLOR` error; instrumentation removes such colourings before a scene first runs.

Every preview is also watched frame by frame (one frame per 1.5 s) by a vision model for text overlaps, lines through text, objects cut off at the frame edge, pile-ups and words or numbers drawn in two colours. Each reported defect is confirmed on a full-size frame before it counts; confirmed defects go to repair, then to one fresh redesign, and the final render gets one more look. A defect that survives is listed in `visual_review.json` and the run is marked for review.

Frames are extracted at narration boundaries, issue timestamps, 25/50/75 percent, and the final frame. A repair is accepted only when it renders, changes the checkpoint visuals, lowers the deterministic issue score, and introduces no new safety error. The original always remains available.

## Installation

Requirements:

- Python 3.10+
- Manim Community
- FFmpeg and ffprobe
- MiKTeX or TeX Live

```powershell
pip install -e ".[dev]"
```

Copy `keys.example.env` to `keys.env` or `.env`:

```text
GEMINI_API_KEY=...     # every paid stage: OCR, lesson, narration, code, visual QA, repair, TTS, presenter
# Optional: OPENAI_API_KEY (--tts-provider openai, eval comparisons), ANTHROPIC_API_KEY (eval
# comparisons), DID_API_KEY (--presenter d-id)
```

Only `GEMINI_API_KEY` is required. Text stages run on Gemini 4 Argon; narration uses Gemini TTS
with the prebuilt voice `Sulafat` by default (`--voice` picks another Gemini voice such as Kore or
Puck; `--tts-provider openai` switches to OpenAI `tts-1` with voice `alloy`); the presenter is
Gemini Omni speaking in the same voice. Model ids live in `src/pipeline_v2/model_config.py`.

Missing keys use deterministic local fallbacks unless `--strict-keys` is supplied. Tests always strip credentials and never make paid calls.

## Usage

```powershell
# Brief concept visualizer ($4 budget, up to 12 scenes)
pdf2manim convert document.pdf --quality high

# In-depth lecture with the on-camera presenter ($20 budget, up to 24 scenes, 120 s of presenter)
pdf2manim convert document.pdf --mode deep --quality high --presenter gemini --approve-bridges
```

Useful controls:

```powershell
# Grounded lesson and narration only
pdf2manim convert document.pdf --dry-run

# Disable paid visual repair
pdf2manim convert document.pdf --repair off

# Override the default three improving repair attempts per scene
pdf2manim convert document.pdf --repair eligible --max-repairs-per-scene 2

# Require full coverage and relaxed pacing for a long lecture deck
pdf2manim convert document.pdf --min-scenes 18 --max-scenes 20 --pacing relaxed --quality high --repair eligible

# Audit verifier findings without letting them reject a renderable scene
pdf2manim convert document.pdf --verifier-mode audit --repair off

# Generate code without Manim rendering
pdf2manim convert document.pdf --skip-render

# Withhold the official final video if any required scene/audio/check fails
pdf2manim convert document.pdf --policy strict

# Require every configured provider key; never use local content fallbacks
pdf2manim convert document.pdf --strict-keys

# Bound external and local concurrency
pdf2manim convert document.pdf --api-workers 4 --code-workers 3 --preview-workers 2 --render-workers 1

# Show scenes about a drone's parts, rotors, control surfaces or attitude as lit 3D renders (needs Blender)
pdf2manim convert document.pdf --object-shots auto --max-object-shots 6
```

`--object-shots auto` (off by default) asks a model which scenes are about the physical craft and
renders those as a Blender shot of a trusted quadcopter or fixed-wing model, with labels, captions and
equations drawn by Manim on top. A scene whose visual contract is a derivation, plot or worked
example stays 2D, and so does any 3D shot that fails to plan or render. The picks and the reasons
for each are written to `object_shots.json` in the run folder. Blender is found through
`PDF2MANIM_BLENDER`, then `PATH`. Rendering is serial and slow (about 0.3 to 1 s per frame at
1080p), so a run is capped at 480 s of 3D.

The default 12-scene ceiling keeps short lessons concise. `--max-scenes` is only a ceiling;
`--min-scenes` is the hard scene floor. If the lesson model returns fewer scenes than that floor,
V2 replans once and then fails clearly instead of silently accepting a short lesson. Setting either
an explicit floor or a ceiling above 12 activates full-coverage planning: every substantive page
and distinct definition, derivation, algorithm, example family, and conclusion must be represented.
`--pacing relaxed` targets 115 spoken words per minute, slows OpenAI audio further (Gemini audio is not stretched), and asks
for less visual work per beat so animation calls are not squeezed into short windows. Longer plans
also receive larger lesson and narration output budgets. The maximum supported scene value
is 24; splitting by topic is still preferable when one source contains several independent courses.

The default worker limits are four global API calls, four TTS jobs, three code jobs, two previews, one vision repair, one final Manim render, and one FFmpeg composition. The creative scaffold is local, so scene code generation starts as soon as its measured audio is ready.

V2 plans short lessons as roughly four to six substantial scenes. Narration beats carry a speaking role, pause cue, transition note, and one visual action. TTS receives punctuated beat paragraphs and a two-second trailing buffer before the next scene. Gemini TTS is directed to speak at teaching pace and is not time-stretched; OpenAI TTS (`--tts-provider openai`) is slowed slightly without changing pitch. The measured paced audio remains authoritative for animation timing, giving the final animation room to finish after narration stops.

Code generation receives a compact summary of the previous three scenes: their visual objectives, facts already shown, and constructions that must not be replayed. A local frame-sequence check also logs `REDUNDANT_VISUAL_REPLAY` when adjacent scenes look nearly identical; this is advisory and makes no paid call.

## Resume and Reports

Press `Ctrl+C` once to stop. V2 checkpoints running work, terminates active Manim children, and keeps every successful task and paid response.

```powershell
pdf2manim resume output\document\RUN_ID
pdf2manim resume output\document\RUN_ID --max-cost 1.50
pdf2manim status output\document\RUN_ID
pdf2manim report output\document\RUN_ID
```

Retry one or more scenes by naming the exact run directory and scene IDs shown in its report. The command keeps the original grounded plan and TTS, regenerates only the selected Manim scenes, runs preview/repair/render again, and rebuilds `final.mp4` from every scene in order.

```powershell
pdf2manim retry-scenes output\document\RUN_ID scene_002
pdf2manim retry-scenes output\document\RUN_ID scene_002 scene_005 --max-cost 1.50
```

`--max-cost` is the new total ceiling for that run, not an additional allowance. Retry attempts and costs are appended to the same `run.db`, `events.jsonl`, and report.

Each ignored `output/{document}/{run_id}/` directory contains:

- `run.json`: configuration, Git commit, environment, final status, and outputs
- `run.db`: SQLite WAL task, cache, attempt, and budget state
- `events.jsonl`: complete structured stage/scene/worker/provider timeline
- `pipeline.log`: concise chronological human log
- `storyboard.json` and `storyboard.md`: objectives, scene descriptions, narration, beats, and sources
- `costs.json`: reservations and actual usage by call, stage, provider, and model
- `report.html`: scene outcomes, failures, findings, timing, cost, and artifact links
- `prompts/`: redacted model-visible requests and responses
- `scenes/{scene_id}/`: narration, audio, local scaffold, `model_raw.py`, instrumented original/repaired/final code, traces, screenshots, diagnostics, render logs, and videos

Credentials, authorization headers, environment secrets, generated media, databases, prompts, and run artifacts are gitignored and redacted before persistence.

## Cost and Failure Policy

The default hard budget is `$4` for a brief video and `$20` for an in-depth lecture (`--max-cost` overrides it). Every paid call atomically reserves its worst-case configured token cost before execution. Actual usage replaces the reservation afterward. A Gemini request with no answer after 15 minutes is abandoned; that and any other ambiguous provider timeout remain conservatively charged and are not retried blindly. The presenter's share is set aside when the run starts: optional polish (visual QA, repairs, redesigns) cannot spend it and is skipped when money runs short, so the presenter is never left with nothing.

Schema failures receive at most one semantic retry. Confirmed rate-limit or connection failures receive at most two bounded retries; ambiguous timeouts are never retried automatically. Vision repair allows up to three sequential attempts per scene and has no separate run-wide scene cap; the atomic dollar budget remains the global limit. A scene stops early when it passes, returns unchanged code or visuals, fails to improve deterministic diagnostics, or exhausts the budget. Cache keys include provider, model, prompt version, schema, settings, and inputs, so resume does not repeat completed paid calls.

`standard` substitutes a clearly marked source-page video only when a scene cannot render safely. A successfully rendered Manim scene is retained after bounded repair even when visual findings remain, and is labeled `ACCEPTED_WITH_FINDINGS` rather than silently presented as clean. `strict` keeps visual errors blocking and withholds `final.mp4` if required content is missing. Budget exhaustion produces `PAUSED_BUDGET` and is resumable.

`--verifier-mode enforce` is the default. Errors and repeated text-overlap warnings can trigger bounded repair, while unrelated advisory warnings do not spend repair calls. `--verifier-mode audit` still runs static checks, preview rendering, trace diagnostics, screenshots, and final-render diagnostics, but visual findings are observational: a safe scene that renders continues and receives an `AUDIT_ACCEPTED` status. In audit mode, `--repair eligible` only repairs scripts that fail to render; it does not repair overlap or layout findings, preserving those findings for evaluation. Static safety and actual render failures remain blocking in every mode.

## Presenter

`--presenter gemini` adds a fictional on-camera lecturer, labelled "AI-generated presenter",
between Manim scenes; it never replaces a scene. The opening bridge says the lesson's hook. In
an in-depth lecture an intro bridge comes before each new chapter and each hard step (a
derivation or connection that does not continue one): it names the earlier result the part
builds on, or the problem a new idea is for, then what the part sets out to get. Bridges are
written by the model and checked for length and repetition; one that fails twice is dropped
rather than spoken from a template.

Bridges are proposed in `presenter/bridges.json` and render only once approved
(`--approve-bridges`, or `pdf2manim bridges RUN_DIR --approve all` then `resume`). The
presenter cap (`--max-presenter-seconds`, 60 s brief / 120 s deep) goes to the opening, then
chapter intros, then hard steps. A planned bridge that does not reach the screen is listed in
`presenter/render.json` and marks the run for review. `--presenter d-id` uses a consented
avatar of a real professor instead (`--profile`, `--avatar-image-url`, `DID_API_KEY`); consent
and identity verification are checked before any vendor call.

## Scene Evaluation

The evaluation pipeline freezes scene inputs from completed V2 runs, then compares code models
without rerunning extraction, lesson planning, narration, or TTS. Generator evaluation disables
repair and deterministic source fallback, so a failed model output remains a measured failure.

Create a benchmark by adding scenes from one or more existing runs:

```powershell
pdf2manim eval build output\DOCUMENT\RUN_ID --benchmark evals\benchmarks\scene-v1 `
  --scene scene_01 --scene scene_03 --category geometry
pdf2manim eval validate evals\benchmarks\scene-v1
pdf2manim eval plan evals\benchmarks\scene-v1 --model gemini --track generator
```

Run one or more models against identical inputs. `gemini` and `gemma` are built-in aliases;
custom models use `alias=provider:model-name`.

```powershell
pdf2manim eval run evals\benchmarks\scene-v1 --track generator `
  --model gemini --model gemma --quality low --workers 2 --max-cost 2.00
```

`generator` performs exactly one generation and no repair. `repair` starts from the frozen
original code and diagnostics. `production` generates a candidate and permits one repair only
when deterministic diagnostics justify it. A production repair replaces the original only when
it renders safely and lowers the issue score.

Evaluation runs are resumable and stored under the ignored `evals/runs/` directory:

```powershell
pdf2manim eval resume evals\runs\EVALUATION_ID
pdf2manim eval status evals\runs\EVALUATION_ID
pdf2manim eval report evals\runs\EVALUATION_ID
pdf2manim eval review evals\runs\EVALUATION_ID
```

The last command starts a local dashboard at `http://127.0.0.1:8765`. It provides summary and
artifact tables, anonymized candidate videos, representative frames, diagnostics, code, prompts,
responses, and five-axis human ratings. Ratings are appended to `review/ratings.jsonl`. Use
`--retry-interrupted` only when intentionally repeating a candidate that may have reached a
provider before interruption.

## Professor Controls and Delivery Checks

```powershell
pdf2manim plan notes.pdf -o concept_plan.yaml
pdf2manim convert notes.pdf --plan concept_plan.yaml --brief brief.md --target-minutes 3 --quality high
pdf2manim convert notes.pdf --render-sandbox docker --sandbox-image pdf2manim:latest
pdf2manim revise output\DOCUMENT\RUN_ID --fix-visual "scene_001=Move labels apart" --dry-run
pdf2manim revise output\DOCUMENT\RUN_ID --fix-visual "scene_001=Move labels apart" --yes
```

`--brief` is interpreted locally and its reading is printed before conversion;
use `--directives FILE` for an explicit structured reading instead. The brief's
duration overrides `--target-minutes`. `plan` makes a local source-derived outline
without paid calls; review its titles, goals, depth and source references before
using it. Scope and notation checks are written to `compliance.json`.

Delivery checks are on by default (`--no-delivery-check` disables them). They
write `delivery_report.json` and flag stream, duration, silence, loudness and
clipped-speech issues (speech touching a clip's first or last frame). Before
narration is written, the hook is checked sentence by sentence and rewritten
until a first-time listener can follow it; a hook that still does not follow
marks the run for review. Standard policy retains a video marked
`PARTIAL_SUCCESS`; strict policy withholds its official final path when checks
fail. Silent offline timing audio is identified as a placeholder, not treated
as failed spoken narration.

Native rendering strips secrets and changes working directory but is not a
security sandbox. Docker mode adds network and resource isolation and requires
the image to be built locally.

A Gradio web demo wraps `convert`: `pip install -e ".[demo]"`, then `python app.py`.

## Testing

```powershell
# The hermetic suite (no keys, no network), including real local Manim/FFmpeg smokes
pytest

# Tests against real providers (needs keys, costs money)
pytest -m live_api

ruff check src tests app.py
```

Production execution should still use a networkless, non-root container with CPU/memory/time limits and only the run directory writable. The AST gate is deliberately conservative but is not a complete operating-system sandbox.

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

## Contributors

- **Parth Agarwal**
- **Sumit Galgalkar**
- **Divyansh Bisht**
- **Vignesh KS**
