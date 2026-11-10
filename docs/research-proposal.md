# Research Proposal — From Documents to Vignettes: Coverage-Guaranteed Generation of Concept-Animation Series from Academic PDFs

**Team:** Parth Agarwal, Sumit Galgalkar, Divyansh Bisht, Vignesh KS (BITS Pilani)
**System (working name):** PDF2Manim · **Proposed benchmark:** Doc2VidBench
**Date:** 8 July 2026 · **Status:** seeking faculty advisor, feedback, and funding for evaluation

---

## 1. Executive summary

We have built an agent-orchestrated pipeline that converts a full academic PDF into a **series of short, 3Blue1Brown-style animated vignettes** (8–45 s each, one concept per video), rendered via the Manim engine with synchronized narration. The system is operational end-to-end: our latest run converted a paper on the attention mechanism into **20/20 successfully rendered 1080p60 vignettes with narration, zero failed scenes**.

Generating explanatory animations from a *short prompt* is now an established research task — the two anchor papers were published at **ACL 2025** (TheoremExplainAgent) and **ICML 2026** (Code2Video) — and the field's dominant failure mode (broken visual layout) attracted at least three dedicated papers in the first half of 2026. What no existing system does is start from a **whole document** and produce a **faithful, complete** set of visual explanations: every published system compresses its input into a single video from a prompt averaging a few words, with no notion of source coverage.

We propose a paper whose headline contribution is exactly that task — document-grounded animation-series generation with **coverage guarantees** — supported by a new benchmark (Doc2VidBench), head-to-head results on the two existing public benchmarks, ablations of our architectural novelties, and a small human study. Estimated API budget: **$2,000–3,500** (floor of $500–800 for a workshop-grade version). Target path: arXiv preprint + NeurIPS 2026 workshop this autumn, then a full submission to ICLR 2027 or ACL Rolling Review.

---

## 2. Background and motivation

Two facts motivate this line of work:

1. **Pixel-space video models fail at instructional content.** KIVI-Bench (June 2026) evaluated seven state-of-the-art text-to-video models on 1,080 information-seeking prompts and found they systematically lag humans on factuality, procedural correctness, and clear information presentation. Code-rendered generation — where an LLM writes deterministic animation code (Manim) instead of generating pixels — is currently the credible path to *correct* educational video: it is interpretable, editable, exactly renderable, and cheap.

2. **Demand is real.** Baidu's LASEV system (Feb 2026) reports deploying an LLM multi-agent educational-video pipeline at over one million videos per day. On the research side, TheoremExplainAgent (ACL 2025) and Code2Video (ICML 2026) established benchmarks and metrics that make new systems directly comparable.

But the existing task formulation is narrow: a topic prompt (Code2Video's inputs average **6.3 words**) or a single theorem statement in, **one** monolithic video out. Study material does not arrive as six-word prompts. Students and educators start from documents — papers, textbook chapters, lecture notes — and need the *whole* document explained, not a lossy highlight reel. Nobody measures whether a generated video actually covers its source; the only prior PDF-input system (Manimator, 2025) collapses an entire paper into one video and makes no coverage claims at all.

**Our thesis:** the right output for a document is not one long video but a *series of single-concept vignettes* that provably covers the source — and producing that series reliably requires planning in a structured visual representation rather than free-form code generation.

---

## 3. Related work and positioning

| System | Venue | Input | Output | Source coverage |
|---|---|---|---|---|
| TheoremExplainAgent ([2502.19400](https://arxiv.org/abs/2502.19400)) | ACL 2025 | theorem statement | one 5+ min Manim video | — |
| Code2Video ([2510.01174](https://arxiv.org/abs/2510.01174)) | ICML 2026 | ~6-word topic | one ~2 min Manim video | — |
| Manimator ([2507.14306](https://arxiv.org/abs/2507.14306)) | arXiv only | prompt **or PDF** | **one** video, no narration | none measured |
| OmniManim ([2605.15585](https://arxiv.org/abs/2605.15585)) | arXiv 5/26 | NL specification | animation code | — |
| ManimTrainer/-Agent ([2604.18364](https://arxiv.org/abs/2604.18364)) | arXiv 4/26 | prompt | animation code (trained open models) | — |
| LASEV ([2602.11790](https://arxiv.org/abs/2602.11790)) | arXiv 2/26 | exercise problem | template-compiled video | — |
| Paper2Video ([2510.05096](https://arxiv.org/abs/2510.05096)), PresentAgent-2, Auto-Slides, ArcDeck | NeurIPS'25 wksp / arXiv | paper | *presentation* video (slides + talking head) | partial (slide fidelity) |
| KIVI-Bench ([2606.01285](https://arxiv.org/abs/2606.01285)) | arXiv 6/26 | prompt | pixel T2V evaluation | — |
| **PDF2Manim (ours)** | — | **full PDF** | **series of 8–45 s concept vignettes + narration** | **guaranteed by construction, measured** |

Three positioning notes:

- **The layout lane is crowded; we do not lead with it.** TheoremExplainAgent named element layout as its dominant failure mode, and 2026 has already produced three responses: Code2Video's VLM Critic with a 6×6 visual-anchor grid, OmniManim's render-feedback-aware generation with a bounding-box-predicting Vision Agent, and ManimTrainer's GRPO training that directly rewards overlap-free frames. Our layout machinery (typed position plans, safe-area clamping, overlap nudging, deterministic frame QA) is competitive engineering, but in the paper it plays a supporting role and an ablation — not the headline.
- **Presentation-video work is adjacent, not competing.** Paper2Video and the PresentAgent family generate slides with talking heads; the output medium (slide decks) and the pedagogy (narrated summary) are different from concept animation. We cite them as the document-input precedent and inherit their fidelity-metric ideas.
- **The document→animation-series task is unclaimed.** Across all of the above there is no system that (a) takes a full document, (b) emits a series of single-concept animations, and (c) guarantees or even measures coverage of the source. That is the gap this paper occupies.

---

## 4. Our novelties

**N1 — Coverage-guaranteed document grounding (headline).** A document segmenter partitions the source into ordered, non-overlapping segments (~half a page, tunable via `--granularity`); one narration-beat script is generated per segment under a **concept ledger** ("introduce once, reference later"); a deterministic chunker groups beats into vignette-sized scenes that never cross segment boundaries. Coverage of every segment **exactly once** holds by construction, and gaps/redundancy are detected and reported. No published system has any coverage mechanism.

**N2 — A schema-validated visual intermediate representation (IR).** Scene plans are typed artifacts, not prose: each visual object carries a `primitive` from a **closed, schema-validated catalog** plus `args`, an `(x, y)` position, a `(t_in, t_out)` visibility window, and continuity keys. Hallucinated Manim classes are rejected at the schema boundary *before* render time, and the full plan is forwarded to the code generator as a binding contract. This contrasts with Code2Video (prompt-level anchor grids) and OmniManim (learned bounding-box priors): our IR is a *validated interface* between planning and coding, which makes failures attributable and plans auditable.

**N3 — A visual-archetype library: pedagogy as retrieval.** Eleven curated concept-family → visual-pattern mappings (tangent-sweep for derivatives, tip-to-tail for vectors, grid-morph for matrices, …) distilled from mathematical-visualization practice. A keyword classifier matches each scene's concept family and injects the proven pattern into the planner prompt; a **non-text-visual invariant** retries any plan that regresses to a text wall. Registry-integrity tests guarantee archetypes can only recommend catalog-legal primitives. No prior system encodes *pedagogical* visual patterns as a retrievable library.

**N4 — Deterministic, near-zero-cost frame-level QA.** Rendered keyframes are sampled via FFmpeg and judged with pure numpy/PIL diagnostics — mostly-empty frames, partially blank regions, static "still-slide" scenes, ink-at-border violations — feeding concrete rewrite directions back to the code generator. Where Code2Video and OmniManim spend VLM calls on every critique round, our first QA tier costs effectively nothing, letting us quantify the **cost–quality frontier** of quality loops (deterministic vs VLM vs both).

**N5 — Cross-vignette continuity.** A NarrativeContext briefing (concepts already taught, live objects, running storyline) replaces the raw PDF in per-scene prompts; carried-over objects are derived deterministically from visibility intervals and threaded into the next scene's plan and code. Prior systems generate scenes quasi-independently; series-level visual grammar is unstudied.

**N6 — A threat model for generated animation code.** Rendering means executing LLM-written Python locally, and a *malicious PDF is a prompt-injection vector into that code*. Our validator AST-screens every scene (import allowlist, no `eval`/`exec`/`open`, no reflection escapes) before execution. To our knowledge no paper in this literature has any security analysis; this is a small but citable first.

Supporting engineering (reported, not claimed as novel): visual-first pacing with an 8 s floor and no dead-air padding; parallel render/TTS fan-out; per-scene failure isolation; provider-level prompt caching; a 739-test hermetic suite; per-run cost accounting.

---

## 5. Research questions

- **RQ1 (Coverage).** Can an agentic pipeline convert full documents into vignette series with near-total concept coverage, *without* per-vignette quality falling below prompt-scoped state of the art? *H1: coverage recall > 0.9 at per-vignette quality within 5% of TEA/Code2Video on shared metrics.*
- **RQ2 (Visual IR).** Does planning in a closed, schema-validated visual IR with archetypes beat free-form code generation and prompt-level spatial guidance on layout and visual-relevance metrics, at equal model strength? *H2: significant gains on Element Layout and Visual Relevance vs the −IR ablation.*
- **RQ3 (QA economics).** What fraction of the quality gain from VLM-critic loops do deterministic pixel diagnostics recover, at what cost ratio? *H3: ≥50% of the gain at <5% of the critique cost.*
- **RQ4 (Format pedagogy).** Do vignette series produce better comprehension than a single monolithic video of the same content? *H4: higher quiz scores and preference rates for the series format.*

---

## 6. Evaluation methodology, step by step

### Step 0 — Freeze and instrument (week 1–2)
Freeze the pipeline configuration for the study; fix the manifest cost tracker so **all** LLM calls are recorded (the 2026-07-07 attention run recorded only TTS spend — this must be repaired before any cost table is publishable); choose the primary code-generation model; select 5 internal validation documents and confirm output quality with a rubric before spending on benchmarks.

### Step 1 — Judge harness (week 1–3)
Reuse the **released** evaluation stacks rather than inventing our own: TheoremExplainAgent's five-dimension VLM judge (Accuracy & Depth, Visual Relevance, Logical Flow, Element Layout, Visual Consistency) and Code2Video's TeachQuiz protocol. Add reliability controls: re-judge 50 videos twice (self-agreement), cross-check with a second VLM judge, and correlate a 30-video sample against human ratings. All baseline comparisons use *our* judge harness on *rerun* baseline outputs — never numbers copied across papers.

### Step 2 — TheoremExplainBench, 240 theorems (weeks 3–5) — *primary head-to-head*
TEB is public (MIT license). Build a thin input adapter (theorem statement + context → mini-document). Run our full pipeline on all 240 items; rerun TheoremExplainAgent (code is public) on a stratified 60-item subset under the identical judge; include Manimator's reported numbers as secondary reference. Report: five judge dimensions, render success rate (TEA's o3-mini reference: 93.8%), cost per item, wall-clock time.

### Step 3 — MMMC, 117 topics (weeks 4–6) — *secondary head-to-head*
Code2Video's benchmark (public, derived from the 3Blue1Brown corpus) with TeachQuiz as the flagship metric. Run ours in topic mode (the segmenter degenerates to a generated concept outline); rerun Code2Video on a ~30-topic subset under our judge. This is also the fairest arena for the cost comparison (their reported reference: ~43K tokens/topic on Claude Opus 4.1).

### Step 4 — Doc2VidBench: our new benchmark (weeks 5–9) — *the centerpiece*
- **Corpus:** 40 documents — ~15 conference/arXiv papers (CS/ML/math/physics), ~15 chapters from openly licensed textbooks (e.g., OpenStax), ~10 lecture-note sets; stratified by length and math density.
- **Annotation:** two annotators independently build a **concept inventory** per document (the checklist of concepts a complete explanation must visualize); disagreements adjudicated by a third. Inter-annotator agreement reported.
- **Metrics:** *CoverageRecall* (inventory concepts visualized ÷ total), *Redundancy* (concepts re-taught), *SegmentFaithfulness* (VLM judges each vignette against its source segment for factual consistency), per-vignette TEB dimensions, and a document-level TeachQuiz-style comprehension test.
- **Baselines:** Manimator (public, the only prior PDF-input system); Code2Video fed per-section topic summaries (best-effort adaptation, documented); our own system in single-video mode (series vs monolith).
- **Release:** documents, inventories, judge prompts, and all generated videos, permissively licensed.

### Step 5 — Ablations (weeks 8–10)
On a 50-item TEB subset and a 10-document Doc2VidBench subset, remove one component at a time: (a) archetype library, (b) visual-plan forwarding (planner output discarded → free codegen), (c) deterministic frame QA, (d) continuity context, (e) closed catalog (schema validation off). Report metric deltas *and* cost deltas — (c) directly answers RQ3.

### Step 6 — Model generality (weeks 9–10)
Swap the code-generation model across three tiers (Claude Sonnet-class, GPT-class, an open-weight model such as DeepSeek) on subsets, to show the framework's gains are not one model's quirk.

### Step 7 — Human evaluation (weeks 10–12)
20–30 BITS students, with departmental ethics clearance: (i) blinded pairwise preference, ours vs baselines, ~50 pairs with randomized order; (ii) between-subjects learning study — vignette series vs monolithic video, followed by a content quiz (RQ4). Volunteer raters follow the precedent set by Manimator's evaluation.

### Step 8 — Analysis and release (weeks 11–13)
Failure taxonomy (planner vs codegen vs render vs QA-loop failures); full cost/latency accounting; 3-seed variance on subsets with bootstrap confidence intervals; Wilcoxon signed-rank for pairwise comparisons; release code + benchmark + videos.

---

## 7. Preliminary results

- **End-to-end capability (2026-07-07):** a paper on the attention mechanism → **20/20 vignettes rendered** at 1080p60 with synchronized narration, composed into a final video; zero failed scenes; 24 non-fatal warnings; recorded TTS cost $0.19 (LLM cost capture gap identified and scheduled for repair).
- **Scale exercised:** an earlier 14-page render produced 90 scenes and drove a five-phase quality overhaul (state carry-over between scenes, geometric anchoring helpers, safe-area clamping and overlap resolution, prompt caching).
- **Engineering maturity:** 739 hermetic tests passing without API keys; deterministic mock mode; per-scene failure isolation; reproducible output structure.

Quantitative benchmark results are precisely what this proposal seeks resources to produce.

---

## 8. Timeline and target venues (from July 2026)

| When | Milestone |
|---|---|
| Jul (wks 1–3) | Step 0–1; Doc2VidBench corpus selection; arXiv preprint of system description |
| Aug (wks 4–7) | TEB + MMMC main runs; **NeurIPS 2026 workshop submission** (deadlines typically late Aug–early Sept; AI-for-education / agents workshops) |
| Sep (wks 8–11) | Doc2VidBench annotation + runs; ablations; **ICLR 2027** if results land early (deadline expected ~late Sept, per ICLR 2026's Sept 19) |
| Oct–Nov | Model generality; human study; failure taxonomy |
| Dec | **ACL Rolling Review** (December cycle → ACL 2027) as the primary full-paper target if ICLR was skipped |
| Backup | AIED 2027 / L@S 2027 (education venues, deadlines ~Jan–Feb 2027) |

Precedent supports both tracks: TheoremExplainAgent went to ACL, Code2Video to ICML. The early arXiv preprint matters — four closely related papers appeared in the first half of 2026, and the ShowLab group (Code2Video *and* Paper2Video) is well positioned to extend to document input.

---

## 9. Budget

Grounding from the literature and our own runs: TEA reports $0.10–$4.67 per video depending on model; Code2Video ~43K tokens per topic on Claude Opus 4.1 (≈$2–3); our per-document unit is larger (20–90 vignettes → est. $4–10 generation + ~$1 judging/TTS per document).

| Line item | Estimate (USD) |
|---|---|
| Bring-up + validation (~150 videos) | 150–300 |
| TheoremExplainBench full run + failure reruns | 400–700 |
| MMMC run | 250–400 |
| Doc2VidBench (40 docs × 2 configs) | 400–800 |
| Baseline reruns (TEA, Code2Video, Manimator subsets) | 300–600 |
| Ablations (5 × ~50-item subsets) | 350–600 |
| VLM judging (all systems, reliability checks) | 200–400 |
| Contingency (~35%) | 600–1,100 |
| **Total (target tier)** | **≈ 2,000–3,500** |

Floor of **$500–800** buys a workshop-grade study (TEB subset, 20 documents, 3 ablations, one model). Cost levers already in place or planned: Batch APIs (−50% at both Anthropic and OpenAI; nearly all benchmark runs are batchable), prompt caching (implemented), cheap models for development iterations, low-quality renders until final sweeps, expensive judge reserved for final numbers. We will apply for academic API-credit programs (e.g., OpenAI Researcher Access, Google academic credits), which could realistically cover half the target tier.

**Non-monetary asks:** a faculty advisor for framing, rebuttals, and submission logistics; ethics clearance for the human study; 2 annotators (~30 h each) for concept inventories; 2–3 lab machines with LaTeX + FFmpeg for rendering (CPU-bound, no GPUs required).

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Scooping (fast-moving area; 4 related papers in H1 2026) | arXiv preprint in July; workshop submission in Aug; the coverage task + benchmark is the moat, not the pipeline |
| "Engineering paper" reviews | Benchmark + metrics + ablations as the intellectual core; formal task definition; hypotheses stated up front |
| VLM-judge validity | Reliability protocol in Step 1 (self-agreement, second judge, human correlation); all baselines rerun under one judge |
| Baseline adaptation fairness | Document adaptations exactly; report baselines in their native setting too |
| Render brittleness at benchmark scale (LaTeX/env) | Per-scene failure isolation already built; render success rate is itself a reported metric |
| LLM stochasticity | 3 seeds on subsets, confidence intervals, frozen prompts and model versions |

---

## 11. References

1. Ku et al., *TheoremExplainAgent: Towards Video-based Multimodal Explanations for LLM Theorem Understanding*, ACL 2025. [arXiv:2502.19400](https://arxiv.org/abs/2502.19400)
2. Chen, Lin, Shou, *Code2Video: A Code-centric Paradigm for Educational Video Generation*, ICML 2026. [arXiv:2510.01174](https://arxiv.org/abs/2510.01174)
3. Li et al., *See Before You Code: Learning Visual Priors for Spatially Aware Educational Animation Generation* (OmniManim). [arXiv:2605.15585](https://arxiv.org/abs/2605.15585)
4. *Training and Agentic Inference Strategies for LLM-based Manim Animation Generation* (ManimTrainer/ManimAgent). [arXiv:2604.18364](https://arxiv.org/abs/2604.18364)
5. Samarth P et al., *Manimator: Transforming Research Papers into Visual Explanations*. [arXiv:2507.14306](https://arxiv.org/abs/2507.14306)
6. Yan et al., *Beyond End-to-End Video Models: An LLM-Based Multi-Agent System for Educational Video Generation* (LASEV). [arXiv:2602.11790](https://arxiv.org/abs/2602.11790)
7. Zhu, Lin, Shou, *Paper2Video: Automatic Video Generation from Scientific Papers*, NeurIPS 2025 SEA Workshop. [arXiv:2510.05096](https://arxiv.org/abs/2510.05096)
8. *KIVI: Knowledge-Intensive Video Generation*. [arXiv:2606.01285](https://arxiv.org/abs/2606.01285)
9. Shi et al., *PresentAgent: Multimodal Agent for Presentation Video Generation*. [arXiv:2507.04036](https://arxiv.org/abs/2507.04036) · Wu et al., *PresentAgent-2*. [arXiv:2605.11363](https://hf.co/papers/2605.11363)
10. Liu et al., *Preacher: Paper-to-Video Agentic System*. [arXiv:2508.09632](https://arxiv.org/abs/2508.09632)
11. Liang et al., *VideoAgent: Personalized Synthesis of Scientific Videos*. [arXiv:2509.11253](https://arxiv.org/abs/2509.11253)
12. Xu et al., *SciEducator: Scientific Video Understanding and Educating via Deming-Cycle Multi-Agent System*. [arXiv:2511.17943](https://hf.co/papers/2511.17943)
