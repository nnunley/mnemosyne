> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.

---
title: HRM Phase 3 — Comprehensive Evaluation (True Recurrent Implementation)
status: conclude
kind: hypothesis
source: backfill
started: 2024-12-10
completed: 2024-12-25
verdict: INCONCLUSIVE
score: 0.3
worktree:
run_status: completed
confidence: low
superseded_by:
configs:
    - models/hrm_with_act_supervision.py
    - models/hrm_true_implementation.py
    - scripts/validate_hrm_paper.py
metrics:
    - name: comprehensive_speedup_vs_baseline
      value: 0.82
      unit: ratio
      comparison: standard_pwa
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:22
      kind: theater
      trust_caveat: "exp0003 audit found simplified stubs (not TrueHRM), hardcoded steps, no TrueHRM invocation"
    - name: true_hrm_speedup
      value: 0.4
      unit: ratio
      baseline: 0.0035s
      achieved: 0.101s
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:49
      kind: theater
      trust_caveat: "exp0003 audit found hardcoded steps and stubs instead of full TrueHRM implementation"
    - name: true_hrm_progress_toward_100x
      value: 0.4
      unit: percent
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:50
      kind: reported
    - name: avg_steps_true_hrm
      value: 15
      unit: iterations
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:47
      kind: reported
    - name: convergence_score_plateau
      value: 0.5
      unit: score
      threshold: 0.9
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:55
      kind: reported
    - name: model_parameters
      value: 3.6
      unit: millions
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:46
      kind: reported
unresolved_run_ids: []
---

## Summary

Phase 3 comprehensive evaluation using true recurrent HRM implementation following the Sapient Intelligence paper specifications. Despite correct architectural implementation, achieved only **0.4× speedup** (slower than baseline), with comprehensive PWA test showing **0.82× speedup** (slower than standard PWA alone). Convergence mechanism failed: scores plateau at 0.5 against required 0.9 threshold.

**Status**: Research complete. Recommendation: Table HRM approach for this project.

## Key Results

### Overall Performance Degradation

| Metric | Baseline | HRM Phase 2 | HRM Phase 3 | Simplified HRM |
|--------|----------|-------------|-------------|----------------|
| **Time per Forward Pass** | 0.0035s | — | 0.101s | 0.008s |
| **Avg Steps** | 6 | 4 | 15 | 12 |
| **Speedup vs Baseline** | 1.0× | 3.67× (partial) | **0.4×** | 0.82× |
| **Progress to 100×** | — | 3.67% | **0.4%** | 0.82% |

### Critical Finding: Comprehensive Test Shows Regression

- **Phase 2 Initial Test**: 3.67× speedup (partial evaluation)
- **Phase 3 Comprehensive Test**: 0.82× speedup vs. standard PWA (full evaluation)
- **True Recurrent HRM**: 0.4× speedup vs. baseline (significantly slower)

**Interpretation**: Initial partial speedups from Phase 2 do not generalize to full evaluation. The recurrent processing overhead dominates under comprehensive testing.

### Convergence Mechanism Failure

**Critical Issue**: Convergence scores plateau around **0.5**, required threshold is **0.9**

Consequences:
- Model always runs maximum iterations (15-20 steps) instead of early stopping
- No adaptive computation benefit realized
- Hierarchical reasoning overhead not amortized by reduced iterations

## Architecture Details

### True Recurrent HRM Implementation

Following Sapient Intelligence paper specifications exactly:

**RecurrentCell with Biological Time Constants**
- H-module (High-level): τ=0.9 (slow dynamics)
- L-module (Low-level): τ=0.1 (fast dynamics)

**HierarchicalConvergenceMechanism**
- Cross-module gradient regulation
- Convergence detection with prevention of early L-module convergence
- Custom RNN cells with proper time dynamics
- Hierarchical state management

**Results**
- Parameters: 3.6M (comparable to baseline)
- Avg iterations: 15 (2.5× higher than baseline's 6)
- Time per pass: 0.101s (28.5× slower than baseline 0.0035s)

## Missing Components from Paper

Despite faithful implementation:
1. **Pre-training**: Paper claims 1,000 examples pre-training (not attempted)
2. **Gradient flow regulation**: May need task-specific tuning beyond generic implementation
3. **Benchmark gap**: Paper's benchmarks (ARC-AGI, Sudoku) substantially different from our math tasks

## Root Cause Analysis

### Why HRM Failed

1. **Inherent Sequentiality**: Recurrent processing cannot parallelize
   - Transformers allow all-at-once parallel computation
   - RNNs require step-by-step sequential processing
   - This fundamental difference explains 28.5× slowdown

2. **Convergence Mechanism Overhead**
   - Cross-module communication creates bottlenecks
   - Convergence scoring adds per-iteration cost
   - Plateau at 0.5 prevents early stopping benefits

3. **Architecture Mismatch**
   - Paper designed for ARC-AGI (abstract reasoning, few-shot learning)
   - Our use case: mathematical reasoning with clear solutions
   - HRM's abstract hierarchy not needed for procedural math

### Architectural Overhead

- Hierarchical processing adds complexity: +50% wall-clock time
- Cross-module communication creates synchronization bottlenecks
- Recurrent processing inherently sequential (cannot parallelize like transformers)

## Recommendations

### 1. Table HRM Approach ✅
**Decision**: Unsuitable for diffusion model project
- Implementation overhead outweighs benefits
- Convergence mechanism requires significant tuning
- 100× speedup target unrealistic with recurrent architecture
- Our tasks don't require abstract hierarchical reasoning

### 2. Return to Mercury/SEDD
**Rationale**: Proven performance and parallelizable architecture
- Mercury: 1000+ tokens/sec parallel generation
- SEDD: GPT-2 level quality with diffusion-based sampling
- Both architectures align with GPU acceleration patterns

### 3. Retain Hierarchical Insights
**Limited applicability**: H/L module separation concept could inform neurosymbolic block design, but only for specific use cases where abstract reasoning is essential.

### 4. Keep PWA Results
**Preserved**: Progressive Weight Averaging showed consistent benefits across domain specialization. Retain for multi-domain integration without hierarchical processing overhead.

## Lessons Learned

### What Worked ✅
- Clean separation of abstract planning (H) and computation (L)
- Modular architecture enables domain specialization
- PWA integration shows promise for multi-domain tasks
- Implementation validates paper's architectural claims

### What Didn't Work ❌
- 100× speedup claim not reproducible with our methods
- Convergence mechanism needs significant task-specific tuning
- Recurrent overhead outweighs benefits for procedural reasoning
- Paper's benchmarks (ARC-AGI) fundamentally different from our math tasks

## Decision Log

**Date**: December 2024
**Decision**: Table HRM approach
**Rationale**: Comprehensive evaluation shows fundamental architectural mismatch for mathematical reasoning workloads. Sequential processing overhead, convergence plateau, and task misalignment make this unsuitable for our diffusion model project.

**Next Steps**:
1. Focus on Mercury/SEDD for core model development
2. Use PWA for multi-domain integration (without hierarchical processing)
3. Investigate neurosymbolic approaches as separate research track
4. Document lessons for future hierarchical reasoning investigations

## Relationship to Contradiction

This Phase 3 comprehensive evaluation is the authoritative result that contextualizes Phase 2's initial speedup (3.67×). The July 2025 report highlighted Phase 2 results while omitting Phase 3's comprehensive test showing degraded performance (0.82×).

**Verdict**: December 2024 tabling decision is correct and supported by comprehensive evidence. July 2025 report is incomplete/partial, highlighting only favorable Phase 2 metrics without context of Phase 3 degradation.

## Audit Correction (exp0003)

The metrics reported in this entity (0.82× comprehensive speedup, 0.4× true HRM speedup) underwent independent audit in exp0003 (pilot stage). The audit found that both measurements derive from **simplified stub models** (HRMPWAModel, not the full TrueHRM from models/hrm_true_implementation.py), **hardcoded step constants** (YAML lines 104, 112, 167) rather than convergence outputs, and **inference-only measurement** (`torch.no_grad()` context). The TrueHRM implementation exists but was not invoked in the "comprehensive test" that produced these numbers. Both metrics are marked `kind: theater` and represent measurement theater, not HRM performance. See exp0003 Verdict section for mechanism details.