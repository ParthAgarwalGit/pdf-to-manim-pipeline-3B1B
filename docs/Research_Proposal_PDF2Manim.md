# Research Proposal — From Documents to Vignettes: Coverage-Guaranteed Generation of Concept-Animation Series from Academic PDFs

**Team:** Parth Agarwal, Sumit Galgalkar, Divyansh Bisht, Vignesh KS (BITS Pilani)  
**System (working name):** PDF2Manim · **Proposed benchmark:** Doc2VidBench  
**Date:** August 2026 · **Status:** Project proposal for SRC evaluation & funding  

---

## 1. Executive Summary

We have built an agent-orchestrated pipeline that converts a full academic PDF into a **series of short, 3Blue1Brown-style animated vignettes** (8–45 s each, one concept per video), rendered via the Manim engine with synchronized narration. The system is operational end-to-end: our latest benchmark run converted a complex machine learning paper into **20/20 successfully rendered 1080p60 vignettes with narration and zero failed scenes**.

Generating explanatory animations from a *short prompt* is an established research task (anchor papers: TheoremExplainAgent at ACL 2025, Code2Video at ICML 2026). However, existing systems compress inputs into a single video from prompt averages of a few words, with zero guarantees on source coverage. We propose a document-grounded animation-series generation framework with **coverage guarantees**, supported by a new benchmark (**Doc2VidBench**), head-to-head baseline comparisons, component ablations, visual monotonicity-breaking algorithms, and integrated mentor-style explanations.

The research will be completed over a **6-month timeline** by student co-authors at **zero personnel cost**, requesting a total project budget of **INR 10,00,000 (INR 10 Lakhs)** disbursed in two equal installments of **INR 5 Lakhs**.

---

## 2. Background and Motivation

1. **Pixel-space video models fail at instructional content.** Benchmark evaluations show text-to-video models systematically lag on factuality, procedural correctness, and visual structure. Code-rendered generation (LLM-driven Manim compilation) remains the primary path to reliable, editable, and exact educational animations.
2. **Document-to-video demand is real.** Baidu’s LASEV deploys multi-agent educational video pipelines at scale, yet academia currently lacks methods that process whole academic documents (papers, textbook chapters) into complete, non-lossy visual series.

**Our thesis:** The optimal output for a complete academic document is not a single monolithic video, but a structured *series of single-concept vignettes* that provably covers the source text while breaking presentation monotonicity through integrated mentor/expert explanations.

---

## 3. Related Work and Positioning

| System | Venue | Input | Output | Source Coverage |
| :--- | :--- | :--- | :--- | :--- |
| TheoremExplainAgent | ACL 2025 | Theorem statement | One 5+ min video | None |
| Code2Video | ICML 2026 | ~6-word topic | One ~2 min video | None |
| Manimator | arXiv | Prompt or PDF | Monolithic video (no voice) | Unmeasured |
| OmniManim | arXiv 05/26 | NL spec | Animation code | None |
| **PDF2Manim (Ours)** | **Proposed** | **Full PDF** | **Vignette series + narration + mentor beats** | **Guaranteed & measured** |

---

## 4. Key Novelties and Technical Enhancements

* **N1 — Coverage-Guaranteed Document Grounding:** A document segmenter partitions PDFs into ordered segments; a concept ledger enforces "introduce once, reference later" rules; a deterministic chunker builds vignette-sized scenes without crossing segment boundaries.
* **N2 — Schema-Validated Visual IR:** Typed visual scene plans eliminate LLM code hallucination at the schema boundary before render time.
* **N3 — Visual Archetype Library:** 11 concept-family-to-visual-pattern mappings retrieving proven mathematical visualization templates.
* **N4 — Monotonicity-Breaking & Dynamic Visual Pacing:** Dynamic camera work, varying scene speeds, visual beat resets, and contrast shifts prevent presentation fatigue in multi-vignette series.
* **N5 — Mentor & Professor Explanation Layer:** Integrates explicit mentor persona interventions into the narration and visual plan to address counter-intuitive proof steps or common conceptual traps.
* **N6 — Deterministic Keyframe QA:** Zero-cost PIL/numpy diagnostics check for blank regions, text collisions, and static slides prior to optional VLM critique loops.
* **N7 — Threat Model for Generated Code:** AST screening blocks unsafe execution vectors (allowlisted imports, `eval`/`exec` blocking) before local Python rendering.

---

## 5. Research Questions

* **RQ1 (Coverage):** Can an agentic pipeline convert full documents into vignette series with coverage recall > 0.9 without quality degrading below prompt-scoped baselines?
* **RQ2 (Visual IR & Archetypes):** Does schema-validated visual planning outperform free-form code generation in layout and visual relevance scores?
* **RQ3 (Pacing & Pedagogy):** Do mentor-style explanation beats and monotonicity-breaking visual transitions yield measurable improvements in user comprehension and retention?
* **RQ4 (QA Economics):** What fraction of VLM critique loops can be replaced by deterministic frame-level QA at <5% of the computational cost?

---

## 6. Evaluation Methodology & Step-by-Step Execution

1. **Setup & Instrumentation:** Freeze pipeline configs, repair token/cost tracking, choose base code-generation LLMs, and test against 5 internal validation documents.
2. **Judge Harness Deployment:** Re-use public evaluation stacks (TheoremExplainAgent 5-dimension VLM judge, Code2Video TeachQuiz protocol) with self-agreement and human correlation controls.
3. **Primary Benchmarking:** Execute head-to-head evaluations on 240 TheoremExplainBench items and 117 MMMC topics.
4. **Doc2VidBench Benchmark Construction:** Build a corpus of 40 academic documents (papers, OpenStax chapters, lecture notes) annotated with human concept inventories.
5. **Ablation Studies & Model Generality:** Evaluate pipeline variants (−IR, −Archetypes, −Mentor Layer, −Deterministic QA) across Claude, GPT, and open-weight models.
6. **Human Evaluation Study:** Conduct blinded pairwise preference and learning comprehension studies with 20–30 BITS Pilani student participants.

---

## 7. Work Plan, Milestones, and 6-Month Timeline

* **Phase 1: Setup, Harness & Baseline Validation (Month 1)**
  * Freeze configuration, cost tracking instrumentation, and IR catalog.
  * Implement VLM judge harness, TeachQuiz stack, and deterministic QA.
  * Validate 5 internal documents with mentor-explanation & monotonicity modules.

* **Phase 2: Primary Benchmarking & Doc2VidBench Corpus (Months 2–3)**
  * Run 240 items on TheoremExplainBench and 117 topics on MMMC.
  * Annotate concept inventories for 40 Doc2VidBench documents.
  * **Milestone 1 (End of Month 3):** SRC Progress Evaluation & Primary Benchmark Freeze.

* **Phase 3: Ablations, Model Generality & Human Evaluation (Months 4–5)**
  * Execute 5 core ablation suites (visual IR, archetypes, mentor beats, frame QA).
  * Perform cross-model generality sweeps (Claude, GPT, DeepSeek).
  * Conduct human preference/learning study (20–30 BITS students).

* **Phase 4: Analysis, Code Release & Final Paper Submission (Month 6)**
  * Compile failure taxonomy, latency/cost profiling, and statistical significance.
  * Open-source PDF2Manim codebase, Doc2VidBench dataset, and render assets.
  * **Milestone 2 (End of Month 6):** Final Submission (Target: ACL Rolling Review / ICLR).

---

## 8. Detailed Budget Allocation (in INR)

**Total Allocation:** ₹10,00,000 (INR 10 Lakhs)  
**First Installment (Upon Approval):** ₹5,00,000 (INR 5 Lakhs)  
**Second Installment (Post SRC Review):** ₹5,00,000 (INR 5 Lakhs)  

### Category-Wise Budget Breakdown

| Category | Description & Technical Justification | Total Allocation (INR) |
| :--- | :--- | :--- |
| **1. Personnel Costs** | **₹0** (All project engineering, annotation oversight, and evaluation are managed by student co-authors at zero personnel cost). | **₹0** |
| **2. Equipment & Materials** | Multi-core CPU render server nodes for parallel Manim animation rendering, high-speed SSD storage arrays for 1080p asset caching, and auxiliary compute hardware. | **₹2,50,000** |
| **3. Software & Tools** | LLM API access fees (OpenAI GPT-4o/o3-mini, Anthropic Claude, VLM evaluation judges, and ElevenLabs TTS narration engines) across benchmark runs and ablations. | **₹4,50,000** |
| **4. Travel & Data Collection** | Participant honorariums for BITS student human evaluation studies (20–30 subjects), independent annotator compensation for concept inventory building, and conference presentation travel. | **₹2,00,000** |
| **5. Miscellaneous Expenses** | Open-access publication fees, domain hosting, continuous integration storage, and contingency buffer for LLM token pricing variance or rerun spikes. | **₹1,00,000** |
| **Total** | | **₹10,00,000** |

### Installment Disbursement Schedule

| Category | First Installment: Upon Approval (INR) | Second Installment: Post SRC Review (INR) | Total Allocation (INR) |
| :--- | :--- | :--- | :--- |
| **1. Personnel Costs** | ₹0 | ₹0 | ₹0 |
| **2. Equipment & Materials** | ₹2,50,000 | ₹0 | ₹2,50,000 |
| **3. Software & Tools** | ₹2,00,000 | ₹2,50,000 | ₹4,50,000 |
| **4. Travel & Data Collection** | ₹30,000 | ₹1,70,000 | ₹2,00,000 |
| **5. Miscellaneous Expenses** | ₹20,000 | ₹80,000 | ₹1,00,000 |
| **Installment Subtotal** | **₹5,00,000** | **₹5,00,000** | **₹10,00,000** |

---

## 9. Risk Management & Mitigations

* **Scooping Risk:** Mitigation via immediate arXiv preprint release of core architecture and benchmark specifications during Phase 1.
* **VLM Judge Bias:** Mitigation via dual-judge cross-checking (using independent VLMs) and validation against human rating samples.
* **Rendering Environment Brittleness:** Per-scene sandbox isolation prevents individual LaTeX compilation errors from halting pipeline progression.
* **API Cost Spikes:** Leveraging OpenAI/Anthropic Batch APIs (50% cost reduction) and local caching for development sweeps.
