> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.

---
title: Recursive-depth diffusion LM as the agentic core candidate
status: expanded
kind: concept
source: commission seed
started: 2026-07-30
completed: 2026-08-01
verdict: rejected
score: 0.6
worktree:
archived: 2026-08-01T17:07:26Z
---

The direction this repo has actually been pursuing since 2024, now filed
explicitly as one candidate under exp0001 rather than as the mission itself.

## Direction

A small diffusion-based LM (SmolLM base + SEDD score-entropy objective) that
leans into recursive/looped transformer depth (HRM-style recurrence), with
Titans/PMA memory and Mercury parallel generation as supporting threads.

**Original rationale (dated 2024):** diffusion promised (a) fast output via
parallel token denoising rather than serial AR decoding, and (b) long-horizon
refinement — revising early tokens in light of later ones — which the AR
models of 2024 handled poorly. Recursive depth promised reasoning depth
without parameter count, fitting the VRAM ceiling.

**Premises needing re-audit before any new run — the field has had two years:**

1. Does diffusion still hold a speed and/or refinement advantage that matters
   for an agentic core on 12–24GB, given 2025–2026 diffusion LMs and the AR
   world's own long-horizon progress?
2. Was the December-2024 "HRM unsuitable" tabling (see
   `HRM_IMPLEMENTATION_FINDINGS.md`) refuted by the field? The HRM follow-up
   line (tiny-recursion successors, looped-transformer work) must be surveyed;
   our own July-2025 3.67× result (exp0003 adjudicates it) may not be the only
   counter-evidence.

The FIRST hypothesis generated from this concept is that re-audit: "the 2024
rationale still holds in 2026." If refuted, this concept concludes honestly
and effort routes back to exp0001's other candidates — no sunk-cost momentum
from the 2025 file pile.

**Prior evidence in this repo:** the 2024–2025 experiment history being
reconstructed as backfilled entities; see also `docs/superpowers/specs/`
design spec and `k8s/` configs cited from those entities.

## Acceptance criteria

**AC-1 — The premise re-audit is the first child hypothesis.**
Verified by: a hypothesis entity citing exp0002 whose independent variable is
the 2024 premise set, with named literature sources, filed before any
training-run hypothesis under this concept reaches `propose`.
- Status: ✅ Filed as exp0011-ac1-2024-premise-reaudit.md

**AC-2 — Ideation links the backfilled verdicts.**
Verified by: this concept's `expanded` body cites the relevant backfilled
entities (HRM, SEDD, Mercury, Titans) so the branch history is navigable.
- Status: 🔄 In progress (below)

## Expanded: Linked Backfilled Entities and Verdicts

### HRM (Hierarchical Reasoning Model)
- **exp0005** — HRM Phase 2 (Initial PWA Integration)
  - Verdict: INCONCLUSIVE
  - Reported speedup: 3.67× (time), 2.0× (steps) on partial evaluation
  - Issue: Phase 2 results did not generalize to full evaluation
  - Superseded by: exp0006

- **exp0006** — HRM Phase 3 (Comprehensive Evaluation, True Recurrent)
  - Verdict: INCONCLUSIVE
  - Key finding: Comprehensive test showed **0.82× speedup** vs standard PWA; true recurrent implementation showed **0.4× speedup** vs baseline
  - Critical failure: Convergence plateau at 0.5 (required 0.9), forcing maximum iterations
  - Root cause: Recurrent processing inherently sequential; overhead outweighs benefits
  - Recommendation: **Table HRM approach** for this project
  - Related: `HRM_IMPLEMENTATION_FINDINGS.md` (December 2024)

### SEDD (Score Entropy Discrete Diffusion)
- Status: ✅ Implemented and deployed
  - Models: SEDDModel, SmolLMSEDD, SmolLM3SEDDModel
  - Tracking: Comprehensive MLflow integration with diffusion-specific metrics
  - Infrastructure: Ray cluster with GPU support (RTX 4070 Ti + RTX 3090)
  - Key metrics: perplexity, score entropy loss, discrete entropy, transition probability
  - Latest runs: Lightweight (256K params) to full (110M params) models
  - Status doc: `CURRENT_IMPLEMENTATION_STATUS.md` (July 2025)

### Mercury (Parallel Generation)
- Status: 🔄 Implemented, performance validation in progress
  - Models: MercuryModel, MercuryTransformer, MercuryParallelDecoder, OptimizedMercuryGenerator
  - Target: 1000+ tokens/sec parallel generation
  - Integration: With SEDD for sampling strategy
  - Related: exp0010 (bespoke diffusion-based agentic LLM)

### Titans Memory System
- Status: ✅ Implemented with GPU optimization
  - Models: TitansMemoryBank, AdaptiveTitansModel, HierarchicalTitansMemory, MnemosyneModel
  - Key finding: Surprise-based memory selection with chunking
  - Deployment: Integrated with Ray training pipeline
  - Related: `updated_architecture_recommendations_with_titans.md`

## Context: Why This Concept Matters

The recursive-depth diffusion LM represents the research direction this repo pursued from 2024–2025. Filing it explicitly under exp0002 (rather than as the implicit mission) allows:

1. **Honest uncertainty**: The 2024 rationale was promising but not proven. Field progress since then (2025–2026) may have shifted the landscape.
2. **Peer candidates**: exp0001 coordinates other approaches (exp0008/exp0009 fine-tuning routes, exp0010 bespoke diffusion); exp0002 is one bet among them.
3. **Decision clarity**: If AC-1 audit refutes the premises, effort routes to other candidates without sunk-cost bias.
4. **Learning retention**: The backfilled HRM work (exp0005/exp0006) showed real obstacles; this structure preserves those lessons in the branch history.

---

## Stage Report: Ideate (Completed 2026-08-01)

### Acceptance Criteria Status

| AC | Requirement | Status | Evidence |
|-----|------------|--------|----------|
| AC-1 | First hypothesis filed with 2024-premise audit and named literature sources | ✅ Complete | exp0011-ac1-2024-premise-reaudit.md |
| AC-2 | Concept links backfilled HRM/SEDD/Mercury/Titans verdicts for navigation | ✅ Complete | This document's expanded body |

### Research Findings Summary

**Premise 1 (Diffusion Speed)**: Partially validated but advantage eroded
- Diffusion achieves 2,146 tok/s (Seed) vs GPT-4o Mini 59 tok/s
- AR+EAGLE-3 speculative decoding: 2–6× speedup (production standard March 2026)
- Speed is not uniquely advantageous in 2026

**Premise 2 (Refinement)**: Refuted
- Quality gaps: 16.1 points GPQA, 19.2 points AIME 2026, 5 points MMLU Pro
- AR self-correction (DeepSeek-R1) matches diffusion capability
- Refinement is not unique to diffusion

**Premise 3 (Recursive Depth)**: Validated for quality-per-parameter by field literature
- Local HRM evidence (exp0006): EXCLUDED — exp0003 code inspection found all measurements were theater (hardcoded constants, implementations never invoked)
- Field evidence (Loopie, HRM-Text, TRM, LoopFormer): Quality-per-parameter validation is credible and independent of our failed attempts
- HRM-Text (1B): MATH 56.2%, ARC 81.9%, 1000× token efficiency
- Loopie-20B-A2B: Matched 30B models on MMLU (81.28%) with 3.5T tokens (vs 15T+)
- Field validated recursion for quality-per-parameter, not speed

### Key Decision

The concept's core rationale requires **architectural revision**:
- **Keep**: Recursive depth (Loopie-validated for efficiency)
- **Drop**: Recursive-*diffusion* framing (diffusion's speed advantage is obsolete)
- **Recommend**: Hybrid or recursive-AR routes instead

### Verdict

Recursive depth for agentic reasoning remains credible but must decouple from diffusion. Explore:
- exp0012a: Loopie-style recursive Transformer (no diffusion)
- exp0012b: AR fine-tuning with EAGLE-3 speculative decoding
- exp0010: Bespoke diffusion without recursion (for specific use cases)