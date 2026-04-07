# CTO Technical Audit & Product Roadmap
## PDF-to-3B1B-Video Pipeline
**Date:** April 3, 2026
**Prepared for:** Parth (Founder)

---

## Executive Summary

I've completed a full audit of the codebase (~60 Python modules, 17 test files, 12+ documentation files). The project has a solid architectural foundation — the 8-agent pipeline design with Pydantic contracts, property-based testing, and structured logging is genuinely well-conceived. However, the codebase has **critical runtime bugs** that would prevent it from running in production, a **security vulnerability** (exposed API keys), and significant **structural debt** from having three parallel copies of the same code. Below is everything I found and fixed, plus my recommended path to a shippable product.

---

## Part 1: Bugs Found & Fixed

### CRITICAL (Would crash at runtime)

| # | Bug | File(s) | Fix Applied |
|---|-----|---------|-------------|
| 1 | **`client` vs `self.client`** — Two LLM API calls used bare `client` variable instead of `self.client`, causing NameError at runtime | `src/agents/script_architect.py` (lines 573, 651) | Changed to `self.client.chat.completions.create()` |
| 2 | **Wrong API format for Anthropic** — `animation_generator.py` initialized an `anthropic.Anthropic()` client but called it with OpenAI's `.chat.completions.create()` format instead of Anthropic's `.messages.create()` format | `src/agents/animation_generator.py` (lines 219-233) | Rewrote to use `self.client.messages.create()` with proper Anthropic SDK format, updated model to `claude-sonnet-4-20250514` |
| 3 | **Missing LLM dependencies** — `openai` and `anthropic` packages are imported throughout the code but were missing from `requirements.txt` | `requirements.txt` | Added `openai>=1.0.0` and `anthropic>=0.18.0` |
| 4 | **Python 3.8 incompatibility** — Used `tuple[Dict, List]` (Python 3.10+ syntax) instead of `Tuple` from typing | `src/agents/json_sanitizer.py`, `json_sanitizer.py`, mirrored copy | Changed to `Tuple[]` with proper import |

### HIGH (Data integrity / validation gaps)

| # | Bug | File(s) | Fix Applied |
|---|-----|---------|-------------|
| 5 | **Missing `narration` validators** — `scene_id`, `class_name`, and `code` all had empty-string validators, but `narration` was unvalidated across 3 schemas — meaning the pipeline could produce scenes with blank narration | `animation_code.py`, `storyboard.py`, `scene_processing.py` | Added `validate_narration` field_validator to all 3 schemas |
| 6 | **No concept_id referential integrity** — Scenes could reference concept_ids not present in the concept_hierarchy, causing downstream failures | `storyboard.py` | Added `validate_concept_references` model_validator |
| 7 | **No scene_index consistency check** — scene_index could be wrong vs. actual array position | `storyboard.py` | Added `validate_scene_indices` model_validator |

### MEDIUM (Error handling / observability)

| # | Bug | File(s) | Fix Applied |
|---|-----|---------|-------------|
| 8 | **Silent OCR failure** — OCR output write failures were caught with bare `pass`, giving zero indication of failure | `src/agents/persistence.py` | Added `logging.warning()` for failed writes |
| 9 | **`print()` instead of logging** — LLM failures used `print()` instead of the structured logger, losing error context | `animation_generator.py` (root + src) | Replaced with `logging.getLogger(__name__).error()` |
| 10 | **Exposed API keys** — `keys.env` not explicitly in `.gitignore` (only `.env` was listed) | `.gitignore` | Added `keys.env` and `*.env` patterns |

---

## Part 2: Known Issues NOT Yet Fixed (Decisions Needed)

These require your input before I proceed:

### A. Code Duplication — Three Copies of Everything

The most significant structural problem: the project has the same agents/schemas/orchestrator code in **three locations**:

1. `/src/agents/`, `/src/schemas/`, `/src/orchestrator/` — the "clean" package structure
2. Root-level `.py` files — slightly different versions with extra features
3. `/pdf-to-manim-pipeline-3B1B/src/` — what appears to be an older mirror

The root-level files have diverged from src/ in meaningful ways (e.g., LLM integration is more complete at root level). This creates a maintenance nightmare where fixing a bug in one place doesn't fix it everywhere.

**My recommendation:** Consolidate everything into `src/` as the single source of truth, merge the LLM improvements from root files into `src/`, and delete the root-level duplicates and the mirrored directory.

### B. `visual_intent` Type Inconsistency

In `storyboard.py`, `visual_intent` is a proper `VisualIntent` Pydantic model with typed fields. But in `scene_processing.py` (SceneSpec), `visual_intent` is declared as `Dict[str, Any]` — a raw dictionary. This means the animation generator tries to access `.mathematical_objects` and `.transformations` as attributes (line 186 of animation_generator), but they're dictionary keys, causing AttributeError.

**My recommendation:** Change SceneSpec.visual_intent from `Dict[str, Any]` to the proper `VisualIntent` type, or ensure the animation generator accesses it as a dictionary consistently.

### C. No Actual Video Rendering End-to-End

The pipeline generates Manim `.py` scene files but doesn't actually render them to video. There's a `video_renderer.py` at root level but it's not integrated into the pipeline orchestrator. The pipeline stops at "generate Python files + narration scripts."

**My recommendation:** This is the single biggest gap for a shippable product. See Roadmap below.

### D. No TTS (Text-to-Speech) Integration

The pipeline generates narration text but has no mechanism to convert it to audio. A 3B1B-style video needs voiceover.

### E. No Video Composition Layer

Even if we render Manim scenes and generate TTS audio, there's no component that composites them together into a final video with synced narration.

---

## Part 3: Security Issue — IMMEDIATE ACTION REQUIRED

**Your `keys.env` file contains real API keys in plaintext.** While the file is correctly not tracked by git, these keys have been sitting on disk and could have been exposed.

**Action items for you:**
1. Rotate your OpenAI API key at https://platform.openai.com/api-keys
2. Rotate your Anthropic API key at https://console.anthropic.com/settings/keys
3. Consider using a proper secrets manager or at minimum ensure `keys.env` is loaded via `python-dotenv` with the file outside the repo

---

## Part 4: Product Roadmap — Path to Shippable

### Current State: ~40% complete
The pipeline correctly handles: PDF ingestion, validation, OCR extraction, storyboard generation, JSON sanitization, scene iteration, and Manim code generation. What's missing is everything after code generation.

### Phase 1: Make What Exists Actually Work (2-3 weeks)
**Goal: Run the pipeline end-to-end on a real PDF and get individual Manim scene videos**

1. **Consolidate codebase** — single source of truth in `src/`
2. **Fix `visual_intent` type mismatch** — ensure clean data flow between agents
3. **Integrate `video_renderer.py`** into the pipeline as Agent #9
4. **Add Manim rendering** — execute generated `.py` files via subprocess, capture output `.mp4` files
5. **Add basic error recovery** — if a scene fails to render, skip it and continue
6. **Test with 3-5 real academic PDFs** (linear algebra, calculus, physics)

### Phase 2: Audio & Composition (3-4 weeks)
**Goal: Produce complete videos with synced narration**

7. **Integrate TTS** — Options: OpenAI TTS API (easiest, good quality), ElevenLabs (best quality, higher cost), or Coqui/Bark (open source, self-hosted)
8. **Build composition agent** — FFmpeg-based video+audio merge with timing sync
9. **Narration-to-animation timing** — Adjust scene durations based on TTS audio length
10. **Add intro/outro scenes** — Title card, summary, credits

### Phase 3: Quality & Polish (2-3 weeks)
**Goal: Output that actually looks like 3Blue1Brown**

11. **Manim style library** — Custom 3B1B color palette, camera movements, transition styles
12. **Quality grading** — Use `storyboard_grader.py` to evaluate and iterate on output quality
13. **Multi-pass generation** — Generate, grade, regenerate if score is below threshold
14. **LaTeX rendering validation** — Pre-check all math expressions render correctly

### Phase 4: Ship It (2-3 weeks)
**Goal: Users can upload a PDF and get a video**

15. **Web UI** — Simple upload page (React/Next.js or Streamlit for MVP)
16. **Async processing** — Queue system (Celery/Redis or AWS SQS) for long-running renders
17. **Progress tracking** — Websocket updates showing pipeline stage
18. **Output delivery** — Download link or email when video is ready
19. **Cost controls** — Token usage tracking, per-video cost estimation, rate limiting

### Phase 5: Scale (ongoing)
20. **Caching** — Cache OCR results and storyboards for re-renders
21. **Template library** — Pre-built visual styles beyond 3B1B
22. **Batch processing** — Process textbook chapters as video series
23. **User customization** — Let users choose audience level, verbosity, visual style

---

## Part 5: Architecture Recommendations

### Keep
- The 8-agent linear pipeline design — it's clean and testable
- Pydantic schemas as contracts — this is exactly right
- Property-based testing with Hypothesis — great for determinism guarantees
- Structured JSON logging — essential for debugging production issues
- Retry policies with exponential backoff — production-ready error handling

### Change
- **Drop boto3/AWS dependency for MVP** — S3 integration adds complexity; start with local file I/O
- **Add async support** — The pipeline is purely synchronous; for a web product, you need async processing
- **Replace mock implementations** — Several agents have extensive mock code paths. For shipping, every mock should be replaced with real LLM calls or removed entirely
- **Add a proper CLI** — `argparse` or `click`-based command line interface as the primary entry point
- **Dockerize** — Manim has complex system dependencies (LaTeX, Cairo, FFmpeg). Docker is the only sane way to deploy

### Add
- **Dockerfile** — `FROM manimcommunity/manim:latest` gives you everything you need
- **`pyproject.toml`** — Replace `requirements.txt` with proper Python packaging
- **CI/CD** — GitHub Actions for tests on every push
- **Cost tracking** — Log every LLM API call with token counts and estimated cost

---

## Part 6: Estimated Costs Per Video (Production)

| Component | Cost per 10-page PDF |
|-----------|---------------------|
| OCR (GPT-4o Vision) | ~$0.30-0.50 |
| Storyboard generation (GPT-4o) | ~$0.20-0.40 |
| Manim code generation (Claude) | ~$0.50-1.00 |
| TTS (OpenAI) | ~$0.15-0.30 |
| Compute (rendering) | ~$0.10-0.20 |
| **Total** | **~$1.25-2.40 per video** |

At this cost structure, charging $5-10 per video conversion or $20-50/month subscription would be viable.

---

## Immediate Next Steps (Your Call)

1. **Should I consolidate the three code copies into a single `src/` structure?** This is the highest-impact cleanup.
2. **Which TTS provider do you want to go with?** OpenAI (easy), ElevenLabs (premium), or open-source?
3. **What's the target deployment?** Web app, API service, or desktop tool?
4. **Do you want me to build the Docker setup now?** This would let anyone run the pipeline immediately.

I'm ready to execute on whichever direction you choose. The foundation is solid — we just need to close the gaps between "generates code" and "produces video."
