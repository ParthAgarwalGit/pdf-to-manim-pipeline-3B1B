# Complex visuals beyond flat Manim: realistic plan

Status: plan only, nothing built. Written 2026-12-09 after a draft, a harsh
review by a separate agent, and a check of the review's claims against the code
on `claude/unified-v2` (9a72a4d).

Numbers are tagged **[measured]** (seen on this machine or in this repo),
**[sourced]** (found online, may be stale) or **[assumed]** (my estimate, to be
measured in a spike).

## 1. Bottom line

1. **Your current PDFs almost never need this.** 12 lectures, 183 scenes,
   every title read **[measured]**. They cover ring theory, statistics,
   stochastic calculus, continuum-mechanics derivations, hydrographs and
   agreement protocols. By title, none needs a photoreal or simulated render.
   A handful might gain from **3D Manim** **[my judgement]**: copula density
   surfaces, the Monte Carlo energy landscape, heat-kernel or Fokker-Planck
   surfaces, and rigid-body rotation in continuum mechanics.
2. **So the first build is 3D Manim, not Blender or Veo.** It costs nothing
   per run, stays inside the narration clock and QA loop you already trust,
   and is the only tier with positives in the current corpus.
3. **A drone is reachable inside Manim, but slowly.** A hand-written spike
   rendered a shaded 3D quadrotor in plain Manim **[measured]**
   (`drone-spike.mp4` and `drone-spike-frames.png` next to this file). A
   planar quadrotor model drives it through a gust: it reads as a drone, rolls
   and drifts. Two problems showed up:
   - With no camera follow, it drifted out of frame.
   - It took about 1.5 s per frame at 480p, or about 12 s while a pipeline
     render was running. Rebuilding the model every frame is the likely cost.

   A stylised drone with real dynamics, thrust arrows and synced plots
   explains rotor dynamics better than a photoreal clip does. It will not
   look like a real drone.
4. **The costlier tiers (generated stills, Veo clips, Blender renders) stay
   deferred.** Each needs a target PDF that demonstrably needs it and a spike
   that passes. Each is a 2-3 week build, like the presenter backend.
5. **Cut outright:** Genesis World, Isaac Sim, every MCP server, LangGraph or
   PydanticAI, ElevenLabs or Cartesia, end-to-end generative video. Reasons in
   section 3.

## 2. What the evidence says

- **Corpus** **[measured]**: Modules 7, 8, 9 and 11 (rings, ideals,
  homomorphisms), SDA (copulas, LDA/QDA, logistic regression, Monte Carlo,
  Ito calculus), Continuum Mechanics (energy and entropy balance, frame
  indifference), Hydrograph Analysis, Agreement Protocols.
- **Machine** **[measured]**: RTX 4060 Laptop with 8 GB VRAM, 16 GB RAM,
  Windows 11, global Python 3.12. Blender is not installed.
- **Effort calibration** **[measured]**: the one non-Manim backend so far,
  Gemini presenter clips, took `presenter.py` (1,590 lines) plus
  `gemini_presenter.py` and 11 commits from Nov 17 to Nov 29. Then came
  follow-up fixes for cut-off speech, a stale cache and budget holds. **Plan
  every new backend at 2-3 weeks plus a tail of fixes.**
- **Budget headroom** **[measured on the Nov 24 runs, which predate the $20
  default and skipped bridges for budget]**: those deep runs cost $13-15.
  Treat the $5-7 headroom under $20 as an estimate until SDA (38) reports its
  cost. Brief runs have under $2 spare **[assumed]**.
- **Beat length** **[measured]**: a beat is 20-45 words (`prompt_text.py:328`),
  which is about 9-23 s at 115-135 wpm. Veo clips are 4, 6 or 8 s
  **[sourced]**, so a clip can never cover a whole beat.

## 3. Your document's five architectures

| # | Architecture in the doc | Decision | Why |
|---|---|---|---|
| 1 | Audio-synced Manim with spatial guardrails | **Already have** | V2 already does per-beat TTS timing, TrackedScene geometry (an SGA-style check from generated code) and frame-level visual QA with repair. The doc's ElevenLabs or Cartesia timestamps add nothing, because Gemini TTS already gives beat times. |
| 2 | Blender via MCP | **Defer Blender; never MCP** | MCP is a protocol for an interactive agent driving a GUI app. A batch pipeline calls `blender -b -P script.py` directly. Blender itself waits for a target PDF and a render-time spike (section 7). |
| 3 | MuJoCo or Isaac via MCP | **MuJoCo as a data library, later, if needed; cut Isaac** | We need MuJoCo's physics (`mj_step`), not its renderer, which also removes the Windows offscreen-rendering question. Isaac Sim's recommended spec is far above a 16 GB RAM laptop. |
| 4 | Genesis World with a custom MCP | **Cut** | It is aimed at Linux with CUDA, and Windows is second-class. VRAM needs are unknown on 8 GB, Nyx is a separate renderer, and the API changes between versions. Its strength is coupling fluids, cloth and cables, which no lecture we have needs. |
| 5 | End-to-end generative world | **Reject** | The doc itself ranks it least likely to work. Nothing in it can be checked for correctness. |

## 4. The realistic ladder

| Tier | What | Per-run cost | Status |
|---|---|---|---|
| T0 | 2D Manim (today) | as now | default |
| **T1** | **3D Manim with trusted props** | $0 extra API spend; more render time **[assumed 2-5x per 3D scene]** | **build** |
| **T1b** | **Physics in Manim**: a trusted numpy integrator, with MuJoCo data only for contact-rich systems | $0 | **build after T1, if a target PDF needs dynamics** |
| T2 | Generated still images behind Manim overlays | about $0.13/image **[sourced]** | deferred, spike first |
| T3 | Veo cutaway inside a beat | about $0.10-0.12/s Fast, so $0.80-0.96 per 8 s clip **[sourced, Sept 2026]** | deferred, spike first |
| T4 | Blender render with Manim overlays | $0 API cost; render minutes unknown | deferred, needs your OK to install, then a spike |

### T1: 3D Manim with trusted props (the core build)

**What is blocked today, and the change for each:**

- **`TrackedScene(Scene)` is 2D only.** It pins z=0
  (`tracked_scene.py:137, 258`), uses flat frame margins (384-385) and builds
  its overlap masks with a 2D `Camera` (638-642).
  - **Change:** add `TrackedThreeDScene(ThreeDScene)`. It shares the beat
    clock with `TrackedScene`; factor the clock into a mixin first.
  - Labels, equations and plots go in the fixed-in-frame layer
    (`add_fixed_in_frame_mobjects`), so the existing 2D layout checks apply to
    them unchanged.
  - Bodies in 3D register with a bounding box projected through the
    `ThreeDCamera`, so label-against-body overlap is still checked
    approximately.
- **`pipeline.py:539-544` forces `delivery_mode="manim"` on every scene in
  code.**
  - **Change:** leave `delivery_mode` alone; it means presenter vs Manim. Add
    a separate `visual_tier` field (`"2d"` by default, or `"3d"`), set only by
    the classifier (section 5).
- **`prompt_text.py:361` forbids 3D scenes in `visual_action`.**
  - **Change:** keep the ban for 2D scenes. Scenes the classifier flags get a
    3D variant of the narration and codegen instructions.
  - 2D prompts stay byte-identical, so task hashes and resumes of existing
    runs do not move (you already hit the PROMPT_VERSION resume pitfall once).
- **Generated code may import only manim and numpy, and file readers and numpy
  file I/O are banned** (`manim_verifier/static_verifier.py:18-24, 70-74`;
  `SVGMobject` is blocked even aliased in `pipeline_v2/static_verifier.py:33`).
  - **Change:** props are **trusted code, not files**. Examples are
    `Quadrotor`, `Rotor`, `Pendulum`, `RigidFrame`, `SurfacePlot` and
    `FlowArrows`. They live in a new trusted module, which the pipeline's own
    instrumentation imports; generated code only uses the names.
  - Docker mode sees only the staging folder (`rendering.py:128-131`), so the
    module is copied into staging too.
  - No asset files and no allow-list holes.

**What the spike says T1 must also do** **[measured]**:
- **Build props once and move them with transforms; never rebuild them each
  frame.** The spike rebuilt every frame and paid about 1.5 s per frame at
  480p.
  - Use low-resolution primitives.
  - Render 3D scenes at 30 fps.
  - Give each 3D scene a render-time cap.
  - A 60 s scene at 1080p and 1.5 s per frame would take over an hour.
- **Camera follow is part of the prop API.** `follow(craft, margin)` keeps
  the subject framed; the spike's drone drifted out of frame.

**Second spike: parts, flaps and an exploded view** **[measured]**
(`drone-parts-1080p.mp4`, `drone-parts-frames.png`, `drone_parts_spike.py`).
It is a large, stylised fixed-wing drone:
- callouts on the aileron, elevator, rudder and propeller;
- each control surface highlighted and rotating about its hinge, with a
  caption (roll, pitch, yaw), seen from a close rear-quarter camera;
- then an x-ray shell and an exploded view of the battery, flight
  controller, ESC, GPS and motor, all labelled.

Findings:
- **Built once and moved, it renders at about 0.9 s per frame at 1080p30**,
  while a pipeline render ran beside it (413 frames in 376 s). The earlier
  build-every-frame spike was far slower. A 60 s scene comes to roughly 27
  minutes.
- **Label anchors need the camera matrix refreshed before projecting.**
  `ThreeDCamera.reset_rotation_matrix()` fixes it. Without it the first
  callouts pointed at empty space, because the projection used the default
  camera. That belongs in a trusted `callouts()` helper, not in generated
  code.
- **Labels go in sorted left and right columns, so leader lines never cross.**
  Still to fix: spread labels near their anchors' height, not across the full
  column, to avoid long diagonal lines.
- **Manim draws objects in depth order, not per pixel.** Interior parts showed
  through the opaque fuselage in close views. Props must keep interior parts
  hidden until an explicit reveal (x-ray or explode), and must avoid huge
  single faces next to small ones.
- **Manim cannot slice solids**, so there are no true cross-section cuts. An
  x-ray shell plus an exploded view is the substitute.
- **Parts are diagram-level shapes**: boxes, discs, cylinders and cones.
  Curved fuselages or airfoils need parametric surfaces, which cost more
  render time **[assumed]**.

**Acceptance:**
- A trusted-prop drone scene renders at 1080p30 in under 0.5 s per frame on
  this laptop with no other render running.
- On a labelled set of 3D scenes, at least 90% render within today's repair
  budget.
- The visual-QA defect rate is no worse than in 2D scenes.
- No more than $1 added per video.
- With the flag off, a 2D-only run produces the same task hashes as today.

### T1b: physics in Manim

- **First choice:** a trusted `simulate(f, y0, t)` RK4 helper plus small
  trusted models: planar and 3D quadrotor, pendulum, spring-damper,
  projectile with drag.
  - Generated code describes the system; the trusted helper integrates it.
    That avoids LLM-written integrators, which are the likeliest source of
    silent physics bugs.
- **Checks the frame QA can't do**, written to the trace as findings:
  - NaN or inf values
  - a state leaving its stated bounds
  - energy drift in conservative systems
  - thrust sign and units, checked against the model's mass and g
- **MuJoCo only if a target PDF needs contacts or many linked bodies:**
  1. A trusted pre-render task runs `mj_step` with no rendering.
  2. It writes a downsampled `.npz` into staging.
  3. `TrackedThreeDScene` loads it, the way the trace path arrives today
     through an environment variable.
  4. Generated code reads `self.trajectory`.

  Licences are checked per MuJoCo Menagerie model, since each model has its
  own.

### Deferred tiers: when to start each, and the spike that decides it

- **T2 generated stills.**
  - **Start when** a target PDF has scenes whose point is what a real object
    looks like (a turbine, a catchment, an aircraft).
  - **Spike** (about $2 **[assumed]**): 10 prompts; you judge them.
  - **Pass** if 8/10 are usable with no invented text or labels.
  - **Build:** a trusted `self.backdrop(id)`. It shows an image generated
    and checked before the render, under Manim overlays, with a small
    "illustration" tag.
- **T3 Veo cutaways.**
  - **Start when** T2 is in use and a target PDF needs real-world motion as
    context. Never use Veo to show the dynamics being taught: QA cannot check
    the physics in generated video, and wrong physics misleads students.
  - **Spike** ($5-10): 5 prompts, Fast, 8 s each. It must first confirm that
    your Gemini key can reach Veo at all, since no Veo client exists in `src`.
  - **Pass** if 4/5 clips show no morphing or extra rotors, judged on every
    frame, not on 1.5 s samples.
  - **Build:**
    - A cutaway fills a 4-8 s window inside a beat of at least 9 s; Manim
      holds a quiet frame under it and resumes afterwards.
    - Strip the audio and match frame rate and resolution.
    - Deep mode only, with a budget hold like the presenter's.
    - At most 2 clips per video.
- **T4 Blender.**
  - **Start when** a target PDF needs something T1 visibly can't do: lit
    solid geometry with occlusion, or a long camera fly-through.
  - **Spike:**
    - Needs your OK to download portable Blender.
    - Render a fixed, hand-written drone shot at 1080p with EEVEE.
    - Record seconds per frame and VRAM.
  - **Pass** if a 60 s scene renders in 30 minutes or less (about 1 s per
    frame at 30 fps) without starving the Manim renders of VRAM.
  - **Build:**
    - The LLM fills a typed ShotSpec: assets, camera path keyed to beat ids,
      and a lighting preset. Templates turn it into bpy; the LLM never writes
      free-form bpy.
    - The Manim overlay renders with a transparent background and ffmpeg
      composites it on top.
    - A check projects each body into camera view to prove it is in frame.

## 5. How the orchestrator decides

The draft used a PDF keyword profile plus a free-text "why not Manim" from the
planner. Both fail.
- On your own corpus, "flow" fires on hydrographs and continuum mechanics,
  "mechanism" on agreement protocols, and Brownian motion reads as dynamics.
- A planner offered a costlier option takes it.

**Replace them with:**

1. **A separate classifier pass after planning, not the planner itself.** One
   small Gemini call per lesson, flag-gated and off by default. For each
   scene it returns:
   - `visual_need`, a closed enum: `none`, `surface_3d`, `rigid_motion_3d`,
     `dynamics`, `real_object_look` or `real_world_motion`;
   - `requirement`, one concrete property 2D cannot show (for example "the
     rotor tilt and the path out of the plane");
   - `manim_2d_rendition`, the same visual action as a 2D Manim drawing.
2. **A deterministic gate maps need to tier.**
   - It escalates only to tiers that are built and enabled.
   - Its caps are in seconds of runtime, dollars and render minutes per
     tier, not a percentage of runtime.
   - Scenes in brief mode get T1 at most.
3. **A second check after narration timing exists**, because the planner
   can't see beat lengths:
   - a cutaway window needs a beat of at least 9 s;
   - a 3D scene's estimated render time has to fit the render budget.
4. **The narration stays true on fallback.** Narration is recorded before
   rendering (`prompt_text.py:367`), so escalated beats are written in terms
   both renditions show ("the craft tilts into the gust"). If T1 or above
   fails, the scene falls back to its `manim_2d_rendition`, and the voice
   still matches the picture.
5. **Evaluated before any tier is built.**
   - Run on a labelled set: at least 60 scenes with at least 15 real
     positives, from target PDFs you choose.
   - Targets: precision at least 0.8 and recall at least 0.7.
   - Zero escalations across Modules 7-11 and the SDA lectures, apart from
     the few deliberate `surface_3d` cases.

## 6. Determinism, caching and tests

- **Task hashes** must include the tier, the version of the trusted props
  module, the simulation model hash, and later the Blender version and the
  seed.
- **Veo output is not reproducible.** Cache the clip file by its inputs, and
  never regenerate it on resume.
- **Fakes** for the classifier, integrator, MuJoCo, image generation, Veo and
  Blender, so tests and CI run without a GPU, Blender or paid calls.
  - The physics checks need their own tests: a pendulum that conserves
    energy, and a quadrotor whose hover thrust equals m*g.
- **With every flag off,** a run must match today's runs hash for hash. That
  is a test.

## 7. Phases

| Phase | Work | Effort **[assumed]** | Go/no-go |
|---|---|---|---|
| P0 | You pick 2-3 target PDFs that need complex visuals; build the labelled scene set | 2-3 days (plus your choice of PDFs) | No target PDFs means stop after P2 and only do T1 for surfaces |
| P1 | Classifier in shadow mode (logs needs, changes nothing) | 3-4 days | Precision 0.8 / recall 0.7 on the labelled set |
| P2 | T1: `TrackedThreeDScene`, trusted props, 3D prompt variant, `visual_tier` field | 7-10 days | T1 acceptance (section 4) |
| P3 | T1b: trusted integrator, models and physics checks; MuJoCo data path only if needed (+3 days) | 3-5 days | A drone scene from a target PDF passes its physics checks and visual QA |
| P4+ | T2, T3, T4, each only after its spike passes | 8-15 days each | Per-tier spike (section 4) |

**Committed scope (P0-P3): about 15-22 focused days.** The draft's full ladder
was about 45-60 days, 4-5 times the presenter's effort, mostly for content
that doesn't exist yet.

## 8. What this plan will not do

- No photoreal drone, water, cloth, smoke or cable simulation. The doc's
  test scene (a quadrotor in wind over a water basin, towing a cable past
  banners) is out of scope on this laptop, this budget and this timeline.
- No video model used to show the physics being taught.
- No LLM-written free-form Blender scripts, and no MCP servers in the
  pipeline.
- No change to default runs: every new behaviour is behind a flag that is
  off by default.

## 9. Critique log (draft v1 → this plan)

| Critique | Verdict | What changed |
|---|---|---|
| Corpus has no positives, so tiers would sit unused | Accepted | P0 target PDFs and labelled set first; deferred tiers gated |
| The likeliest failure is presenter-scale effort spent on content that doesn't exist | Accepted | Committed scope cut to P0-P3 |
| PDF keyword profile misfires (flow, mechanism, diffusion) | Accepted | Profile dropped; per-scene closed-enum classifier |
| A planner offered a costlier option over-escalates | Accepted | A separate classifier, a concrete 2D-impossible requirement, a deterministic gate |
| The decision comes before beat timing exists | Accepted | Second check after narration timing |
| Caps were meaningless (20% vs 3 clips) | Accepted | Per-tier caps in seconds, dollars and render minutes |
| Shadow mode can't validate without positives | Accepted | Labelled set with at least 15 positives |
| `delivery_mode` is overwritten in code at `pipeline.py:539-544` | Accepted (verified) | New `visual_tier` field |
| TrackedScene geometry is 2D (z=0, 2D Camera masks) | Accepted (verified) | `TrackedThreeDScene` with fixed-in-frame labels |
| No folder allow-list exists; SVGMobject is blocked | Accepted (verified) | Props are trusted code, not files |
| Trajectory transport was unspecified; numpy file I/O is banned | Accepted (verified) | Trusted base class loads the data; generated code reads `self.trajectory` |
| MuJoCo offscreen spike tests the wrong thing | Accepted | MuJoCo is a data source only |
| No Veo client exists; access unverified | Accepted (verified) | Spike checks access first |
| No beat fits a 4-8 s clip | Partly rejected | A cutaway fills a window inside a beat of at least 9 s, not the whole beat; narration for that window is still hard, so Veo stays deferred |
| Fallback plays narration written for a missing visual | Accepted | Narration that both renditions show, plus a required `manim_2d_rendition` |
| Veo budget barely fits deep headroom | Accepted | Deep only, budget hold, at most 2 clips, deferred |
| QA can't see 3D, physics or video-model failures | Accepted | Projected boxes, numeric physics checks, every-frame Veo review |
| No determinism, caching, tests, licensing or success numbers | Accepted | Sections 4-7 |
| Genesis spike | Accepted | Cut |

## 10. Decisions for you

1. **Decided (2026-12-09): a stylised drone is fine.** The target is a
   shaded, geometric, 3B1B-style craft like the spike, driven by real physics.
   The Blender spike (T4) stays deferred.
2. **Which subjects should this serve?** (drone or UAV dynamics, fluid
   mechanics, robotics or mechanisms, something else). Please send 2-3 PDFs
   that you expect to need it. Without them, only the 3D-surface part of T1
   is justified.
3. **Later:** OK to download portable Blender for the T4 spike, and about
   $10-15 of API spend for the image and Veo spikes, when they come up.

## Sources

- Veo 3.1 pricing (third-party snapshot, Sept 2026):
  https://benchlm.ai/media-pricing/veo,
  https://blog.google/innovation-and-ai/technology/ai/veo-3-1-lite/
- Gemini 3 Pro Image pricing:
  https://www.myarchitectai.com/blog/nano-banana-api-pricing
- Genesis install and platforms:
  https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html
- SGA paper: https://arxiv.org/pdf/2607.18116
- MuJoCo Menagerie (per-model licences):
  https://www.Github.com/google-deepmind/mujoco_menagerie
- LLM-written Blender scripts need feedback loops:
  https://arxiv.org/html/2508.08228v1,
  https://spin.atomicobject.com/blender-scripting-with-ai/
- Remotion licence (three.js alternative, not chosen):
  https://www.remotion.dev/docs/terms
