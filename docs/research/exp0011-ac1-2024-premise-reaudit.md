---
title: AC-1 — 2024 Diffusion Rationale Re-Audit (2026 Field Evidence)
status: propose
kind: hypothesis
source: exp0002 ideate
started: 2026-08-01
completed:
verdict:
score: 0.8
worktree:
run_status:
confidence: medium
---

## Summary

Re-audit of the three core premises underpinning the recursive-depth diffusion LM concept (exp0002), which shaped 2024–2025 research direction. The hypothesis tests whether these premises remain defensible in light of 2025–2026 field developments: (1) diffusion-based parallel token generation speed advantage, (2) long-horizon token refinement advantage, (3) recursive depth reasoning gains without parameter scaling.

**Primary Question**: Does the 2024 rationale ("diffusion + recursion will outperform AR on latency and refinement for an agentic core on 12–24GB") still hold in 2026 given observed progress in:
- Contemporary diffusion LM implementations (Genie, LatentDiffusion for text, CoDi, etc.)
- Autoregressive model improvements in long-horizon refinement (speculative decoding, self-correction, Chain-of-Thought scaling)
- HRM follow-up literature (tiny-recursion, looped transformers, test-time compute scaling)

## Premise Breakdown

### Premise 1: Diffusion-Based Parallel Denoising Speed Advantage
**2024 Claim**: Diffusion models denoise token distributions in parallel over N steps, outperforming autoregressive serial token generation for latency-sensitive inference.

**Mechanism**: N parallel denoising steps vs. N serial AR tokens; parallel denoising can be amortized across fewer wall-clock iterations if done efficiently.

**Invalidation Conditions**:
- Contemporary diffusion LMs (2025–2026) demonstrate ≤1.5× latency improvement vs. AR baselines on comparable hardware (evidence: published benchmarks)
- Parallel denoising overhead (per-step cost, convergence guarantees) cancels speedup benefits
- Speculative decoding or other AR optimizations narrow the gap to <20% latency difference

---

### Premise 2: Long-Horizon Token Refinement (Revision) Advantage
**2024 Claim**: Diffusion models can revise early tokens in light of later context (e.g., token-1 is re-denoised after token-10 is generated), enabling better coherence. Autoregressive models lack this capability at generation time.

**Mechanism**: Bidirectional context in diffusion enables context-aware token revision; AR models fix tokens after generation.

**Invalidation Conditions**:
- Contemporary AR models (2025–2026) achieve comparable quality via (a) layer-wise self-correction, (b) look-ahead decoding, (c) iterative refinement as post-hoc pass
- Measured quality gap (BLEU, perplexity, coherence metrics) on long-horizon tasks is <10% between diffusion and AR with equal inference budget
- Recursive AR models (looped transformers, test-time compute scaling) match or exceed diffusion refinement quality

---

### Premise 3: Recursive Depth for Reasoning Without Parameter Scaling
**2024 Claim**: Looped/recursive transformer depth (similar to HRM) enables reasoning depth without parameter count growth, fitting 12–24GB VRAM constraints.

**Mechanism**: Recurrent processing over T iterations with same parameters; each iteration refines hidden state. Equivalent to multi-layer reasoning without multi-layer weights.

**Invalidation Conditions**:
- HRM implementations (2024 December, this repo) showed ≤0.4× speedup vs baseline (exp0006 verdict)
- Field follow-ups (tiny-recursion, looped-transformer papers 2025–2026) show <2× speedup or require >20% more parameters than single-pass transformer
- Test-time compute scaling (e.g., OpenAI o1-style multiple passes) outperforms recursive depth on quality/latency trade-off
- Architectural overhead (recurrence, convergence detection, state management) outweighs reasoning benefits

---

## Hypothesis

**Null (conservative)**: At least one of the three premises is no longer defensible in 2026, either because the field has advanced counterarguments with published evidence, or because the repo's own December-2024 and July-2025 implementation attempts found fundamental obstacles.

**Alternative (commits exp0002 forward)**: All three premises remain credible given contemporary literature, supported by ≥2 named sources per premise with specific performance claims and ablation data.

## Independent Variable

**The premise set**: Switch from "assume 2024 rationale is valid" to "treat 2024 rationale as provisional pending re-audit with named literature sources."

Evidence sources:
- Published diffusion-LM papers (2025–2026) with latency and quality benchmarks
- Autoregressive long-horizon refinement papers (self-correction, speculative decoding, Layer-Wise Integrated Gradients)
- HRM follow-up work and looped-transformer papers (2025–2026)
- This repo's own backfilled implementation results (exp0005, exp0006, exp0010)

## Held Constant

- Hardware assumptions: 12–24GB single GPU (RTX 3090, RTX 4070 Ti equivalent)
- Task domain: agentic reasoning chains (tool use, multi-step planning)
- Baseline metric: wall-clock latency for a representative 5–10 step inference; quality measured by task success rate or perplexity

## Target Outcomes

1. **Diffusion Speed Claim**: Identify ≥2 contemporary diffusion-LM papers (2025–2026) with measured latency vs. AR baseline on comparable hardware. Record speedup claims and conditions (batch size, model size, inference steps).

2. **Refinement Claim**: Identify ≥2 papers on AR long-horizon refinement (self-correction, speculative decoding, or iterative refinement) with quality comparisons to diffusion or multi-pass AR. Record measured quality gap.

3. **Recursive Depth Claim**: Identify ≥2 field papers on tiny-recursion or looped transformers (2025–2026) with measured speedup or quality gains. Cross-reference against this repo's exp0005/exp0006 results.

4. **Synthesis**: For each premise, assign a verdict (HOLDS / REFUTED / INCONCLUSIVE) with confidence level (high/medium/low) based on evidence weight.

## Acceptance Criteria

**AC-1 — Premise 1 (Diffusion Speed) is Audited**
- Verified by: ≥2 published diffusion-LM papers (2025–2026) with latency benchmarks; speedup vs. AR recorded with conditions (model size, hardware, batch size)
- Falsifiable by: showing that all contemporary diffusion papers claim <1.3× speedup or that speedup claims rely on outdated AR baselines

**AC-2 — Premise 2 (Refinement) is Audited**
- Verified by: ≥2 papers on AR long-horizon refinement (published 2025–2026) with quality-vs-latency Pareto curves; comparison to diffusion or baseline AR recorded
- Falsifiable by: showing that no AR long-horizon refinement work exists, or that AR quality gaps vs. diffusion remain >20% at equal inference budgets

**AC-3 — Premise 3 (Recursive Depth) is Audited**
- Verified by: ≥2 field papers on tiny-recursion or looped transformers (2025–2026) with measured speedup or quality gains; cross-referenced against exp0006 results
- Falsifiable by: showing that looped-transformer papers report no speedup or report overhead-limited speedups (<1.5×)

**AC-4 — Synthesis Verdict is Filed**
- Verified by: a summary verdict (HOLDS / REFUTED / INCONCLUSIVE) for each premise, with confidence levels and citations
- Falsifiable by: producing a summary that omits any of the three premises or cites evidence from before 2025

**AC-5 — Backfilled Entities are Linked**
- Verified by: this hypothesis file contains inline citations to exp0005, exp0006, and exp0010 results in the synthesis section
- Falsifiable by: omitting these backfilled results from the final verdict

---

## Research Notes (In Progress)

*Research task launched 2026-08-01; results to be integrated below.*

### Diffusion LM Evidence (2025–2026)

#### Speed Claims
- [Pending web research]

#### Refinement Claims
- [Pending web research]

---

### Autoregressive Long-Horizon Refinement (2025–2026)

#### Self-Correction and Iterative Refinement
- [Pending web research]

#### Speculative Decoding and Parallel AR
- [Pending web research]

---

### HRM Follow-up Work (Looped Transformers, Tiny-Recursion)

#### Field Follow-ups to HRM
- [Pending web research]

#### Test-Time Compute Scaling
- [Pending web research]

---

## Synthesis (Provisional)

*To be completed after research integration.*

### Premise 1: Diffusion Speed
**Status**: [HOLDS / REFUTED / INCONCLUSIVE]
**Confidence**: [High / Medium / Low]
**Summary**: [Synthesis of evidence]

### Premise 2: Refinement
**Status**: [HOLDS / REFUTED / INCONCLUSIVE]
**Confidence**: [High / Medium / Low]
**Summary**: [Synthesis of evidence]

### Premise 3: Recursive Depth
**Status**: [HOLDS / REFUTED / INCONCLUSIVE]
**Confidence**: [High / Medium / Low]
**Summary**: [Synthesis of evidence]

**Overall Verdict**: The 2024 rationale [remains credible / requires revision / should be tabled] in light of 2026 field evidence.

---

## Related Entities

- **exp0002**: Recursive-depth diffusion LM as agentic core (concept spec)
- **exp0005**: HRM Phase 2 (3.67× speedup claim; subsumed by Phase 3)
- **exp0006**: HRM Phase 3 (true recurrent; 0.4× speedup vs baseline, inconclusive verdict)
- **exp0010**: Bespoke diffusion-based agentic LLM (related hypothesis on diffusion architecture for agentic core)
- **HRM_IMPLEMENTATION_FINDINGS.md**: December 2024 tabling of HRM approach
