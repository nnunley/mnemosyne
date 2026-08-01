---
title: HRM Phase 2 — Initial PWA Integration Test
status: conclude
kind: hypothesis
source: backfill
started: 2024-12-01
completed: 2024-12-15
verdict: INCONCLUSIVE
score: 0.7
worktree:
run_status: completed
confidence: low
superseded_by: exp0006-hrm-phase3-comprehensive-evaluation
configs:
    - k8s/training/hrm-multi-domain-pwa-pipeline.yaml
metrics:
    - name: time_speedup
      value: 3.67
      unit: ratio
      baseline: 0.0025s
      achieved: 0.0007s
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:21
      kind: theater
      trust_caveat: "exp0003 audit found hardcoded step counts and inference-only measurement (torch.no_grad())"
    - name: step_speedup
      value: 2.0
      unit: ratio
      baseline: 8.0
      achieved: 4.0
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:21
      kind: theater
      trust_caveat: "exp0003 audit found hardcoded step counts (lines 51, 59) not derived from algorithm"
    - name: progress_toward_100x
      value: 3.67
      unit: percent
      source: docs/research/HRM_IMPLEMENTATION_FINDINGS.md:21
      kind: reported
unresolved_run_ids:
    - 0bb99352d1b643eaad77416b99e0c2af
---

## Summary

Initial HRM + PWA integration test achieved 3.67× time speedup and 2.0× step reduction (8→4 steps). Domain-specific HRM models (arithmetic, word problems, algebra, geometry) merged with Progressive Weight Averaging showed balanced domain weights (~25% each).

**Status**: Subsumed by Phase 3 comprehensive evaluation (exp0006), which showed degraded performance under full testing.

## Key Results

### Performance Metrics
- **Time Speedup**: 3.67× (0.0025s → 0.0007s vs. baseline)
- **Step Reduction**: 2.0× (8 steps → 4 steps)
  - H-module: 2 steps (abstract planning)
  - L-module: 2 steps (fast computation)
- **Progress Toward 100x Target**: 3.67%

### Domain Specialization (PWA)
- Arithmetic: 24.9%
- Word Problems: 25.1%
- Algebra: 25.0%
- Geometry: 25.0%
- **Finding**: Balanced performance across mathematical domains, no single-domain bias

## Architecture Details

**H-Module (High-level Reasoning)**
- Dimension: 256d
- Attention heads: 4
- Role: Abstract planning layer

**L-Module (Low-level Computation)**
- Dimension: 192d
- Attention heads: 3
- Role: Fast, efficient computation layer

**Integration**: (H + L) / 2 weighted combination

## Technical Achievement

MLflow Experiment ID: 29
MLflow Run ID: 0bb99352d1b643eaad77416b99e0c2af

This test validated:
- ✅ HRM architecture specialization works
- ✅ PWA multi-domain training succeeds
- ✅ H/L module separation enables hierarchical processing
- ⚠️ Speedup metrics valid only for Phase 2 partial evaluation

## Interpretation

This Phase 2 test showed promising initial speedup, leading to Phase 3 comprehensive evaluation. However, the comprehensive test (exp0006) revealed that under full validation, performance degraded to 0.82× (slower than standard PWA alone).

**Lesson**: Initial partial speedups do not guarantee comprehensive performance gains. Phase 3 findings (convergence plateau at 0.5 vs 0.9 threshold, recurrent overhead) indicated architectural limitations.

## Relationship to Contradiction

This entity represents the metrics cited in both:
- `docs/research/HRM_IMPLEMENTATION_FINDINGS.md` (Phase 2 results)
- `docs/HRM_PWA_PERFORMANCE_REPORT.md` (reported as Test 1)

The July report highlighted these Phase 2 results as "HRM is working as intended," but contextualized within the full December findings, they represent preliminary progress that was superseded by Phase 3's comprehensive evaluation.

**Verdict**: Partial success, but insufficient for deployment. Subsumed by more complete Phase 3 analysis.

## Audit Correction (exp0003)

The metrics reported in this entity (3.67× time speedup, 2.0× step speedup) underwent independent audit in exp0003 (pilot stage). The audit found that both measurements derive from **hardcoded step constants** (hrm_vs_pwa_comparison.py lines 51, 59) rather than algorithm outputs, and **inference-only measurement** (`torch.no_grad()` context) rather than training dynamics. Both metrics are marked `kind: theater` and represent measurement theater, not HRM behavior. See exp0003 Verdict section for mechanism details.
