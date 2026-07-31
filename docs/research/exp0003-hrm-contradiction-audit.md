---
title: Adjudicate the HRM contradiction (Dec-2024 tabling vs Jul-2025 3.67x)
status: hypothesis
kind: hypothesis
source: backfill
started: 2026-07-30
completed:
verdict:
score:
worktree:
run_status:
confidence: medium
superseded_by:
configs: []
metrics: []
unresolved_run_ids:
    - 0bb99352d1b643eaad77416b99e0c2af
backfilled_entities:
    - exp0001-hrm-phase2-initial-pwa-integration.md
    - exp0002-hrm-phase3-comprehensive-evaluation.md
---

## Hypothesis

Two research documents report contradictory performance for HRM+PWA:
- December 2024 (`HRM_IMPLEMENTATION_FINDINGS.md`): Comprehensive test shows **0.82× speedup** vs standard PWA (true HRM: 0.4×), convergence plateau at 0.5 vs required 0.9
- July 2025 (`HRM_PWA_PERFORMANCE_REPORT.md`): Phase 2 initial test shows **3.67× time speedup, 2.0× step speedup**

**Primary question**: Are the reported numbers trustworthy measurements of the stated quantities? Neither document's claim is valid unless the test code actually measured what is claimed. If both reports describe theater (mocked baselines, stubbed implementations, wrong workloads), the ordering is moot.

**Secondary question** (conditional on primary): Assuming at least one number is real, which result supersedes the other?

Falsifiable outcomes:
1. **Full trust**: Implementation code matches claims; at least one number is real; ordering can be established
2. **Partial trust**: Code shows measurement errors or component mocks; one number degraded but usable
3. **No trust**: Neither report measured the stated quantity; both numbers are theater; contradiction is unresolvable

## Independent variable

Artifact inspection protocol — the evidence question: did the test code measure what the reports claim?

Evidence sources (era's implementations):
- `hrm_vs_pwa_comparison.py` (repo root) — may contain Phase 2/Phase 3 measurement code
- `k8s/test/true-hrm-*.yaml`, `k8s/test/hrm-vs-pwa-*.yaml` — test harnesses with inline Python
- `k8s/training/complete-hrm-act-*.yaml` — training configs, may embed verification
- `pwa_test_results.json` — failed test output (baseline for comparison analysis)

No new runs; evidence reconstructed from committed and loose artifacts.

## Held constant

The source documents and test artifacts as they exist on disk; no edits to code or results during adjudication.

## Target outcomes

- Primary: Trust verdict (full/partial/none) with per-metric assessment (was the baseline correct, was the implementation complete, was the workload appropriate)
- Secondary: If primary yields full or partial trust, ordering of results with `superseded_by` set
- Tertiary: Backfilled entities created only if metrics carry forward at conclude; if no-trust verdict, mark metrics `kind: reported` with trust caveat

## Protocol — Analysis Rules (G9: defined before evidence gathering)

**Rule 1 — Baseline Definition**
Inspect test code to identify the baseline against which "speedup" is computed. Record:
- Baseline model architecture (transformer, RNN, or other)
- Baseline model parameters and layer count
- Baseline inference/training code path
Evidence: grep/trace execution path in code to compare-point

**Rule 2 — Implementation Completeness**
Determine whether "true HRM" and "HRM+PWA" code implement the full architecture or use stubs.
- True HRM: Verify RecurrentCell with time constants (τ=0.9, τ=0.1), HierarchicalConvergenceMechanism, cross-module gradients
- HRM+PWA: Verify domain-specific models trained and merged, not mocked weights
Evidence: search for architectural components (RecurrentCell, convergence detection, PWA merging logic) in code; check for mock/stub markers

**Rule 3 — Workload Characterization**
Identify what data/tasks the tests measured against:
- Sample count (single example, batch, full dataset)
- Task domain (arithmetic, word problems, algebra, geometry, or toy tasks)
- Iteration count / convergence criteria
Evidence: test config parameters, dataset loading code, loop bounds, convergence thresholds

**Rule 4 — Mocking/Isolation Assessment**
Flag any components that are mocked, stubbed, or artificially isolated:
- GPU mocking (code runs on CPU claiming GPU benefit)
- Model weight mocking (random/fixed weights instead of trained)
- Baseline comparison isolation (different input format, different loss function)
Evidence: mock patches, TestDouble patterns, assertion overrides, force-on-device flags

**Rule 5 — Metric Definition Alignment**
Verify that measurement code matches reported metrics:
- "3.67× time speedup": measure wall-clock? Include warmup/overhead? Per-token or per-sequence?
- "2.0× step speedup": measure H+L steps? Or only L steps? How are steps counted (tokens, iterations, gradient updates)?
- "0.82× speedup": compute vs what? Baseline only, or vs other methods?
Evidence: time measurement code (start/stop markers), step counting logic, averaging method

**Confidence downgrade rules**:
- If only one test artifact found (not both code + config): downgrade confidence by 1 level
- If mocking detected: downgrade metric from `kind: reported` to `kind: reported_with_caveat`
- If baseline differs materially from production: mark as partial trust only
- If measurements offline (cluster down, weights unavailable): mark as unresolved

## Acceptance criteria

**AC-1 — All five analysis rules (G9) are pre-registered and testable.**
Verified by: Rules 1–5 defined above, each with specific evidence sources and measurement criteria, before code inspection begins.

**AC-2 — Code inspection locates evidence for each rule.**
Verified by: Finds and excerpts from `hrm_vs_pwa_comparison.py`, `k8s/test/*.yaml`, `k8s/training/complete-hrm-act-*.yaml` matching Rule 1–5 questions.

**AC-3 — Trust verdict is one of: full-trust, partial-trust, no-trust.**
Verified by: Per-metric assessment recorded; confidence downgrade rules applied if mocking, isolation, or measurement misalignment detected.

**AC-4 — Ordering established only if trust verdict permits.**
Verified by: If full or partial trust on at least one metric, backfilled entities created with per-metric `kind: reported` or `kind: reported_with_caveat`; if no-trust, both metrics marked theater and ordering marked unresolved.

## Risk and validity notes

- Code may be stubs, mocks, or toy implementations; inspection must verify that production or realistic-scale code was actually executed
- Test configs may differ from running code (YAML vs runtime overrides); follow execution path, not declarative intent
- Measurements may have been one-off, non-reproducible runs (single example, cherry-picked seeds); note sample size and generalizability
- The 2024–2025 era had resource constraints (cluster restarts, partial deployments); distinguish "code didn't work" from "code wasn't run"

### Feedback Cycles

- Cycle 1: REJECTED — captain gate (propose); Reason: adjudication took reported numbers at face value without inspecting implementations. "A lot of handwaving, in retrospect." Rework: define analysis protocol to inspect actual code, then execute.
- Cycle 2 (current): hypothesis; Protocol defined with 5 rules (G9 discipline applied correctly this time). Ready for pilot execution.

## Gatekeeper review

N/A — this stage defines the inspection protocol; gating occurs after pilot results.

## Pilot result

Not yet executed. Will inspect evidence sources against Rules 1–5 in next stage.

## Run result

Not yet executed.

## Verdict

PENDING — awaiting code inspection against protocol. Initial hypothesis: both reports likely contain theater (mocked baselines or incomplete implementations); confidence in either number is low without evidence inspection.
