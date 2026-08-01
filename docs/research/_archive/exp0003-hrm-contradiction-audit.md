---
title: Adjudicate the HRM contradiction (Dec-2024 tabling vs Jul-2025 3.67x)
status: expanded
kind: hypothesis
source: backfill
started: 2026-07-30
completed: 2026-08-01T17:07:19Z
verdict: rejected
score:
worktree:
run_status: completed
confidence: high
superseded_by:
configs: []
metrics: []
unresolved_run_ids:
    - 0bb99352d1b643eaad77416b99e0c2af
backfilled_entities:
    - exp0005-hrm-phase2-initial-pwa-integration.md
    - exp0006-hrm-phase3-comprehensive-evaluation.md
archived: 2026-08-01T17:07:19Z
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
**Execution-verification step**: For RecurrentCell and any detected architectural component, trace the call path to confirm it was actually invoked during the test run. Acceptable evidence includes: (1) call stack in test output/logs showing function entry; (2) git blame showing component was not deleted; (3) pytest parametrization or test fixture linking component to active test. Mere presence in file ≠ usage in test.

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
Verify that measurement code matches reported metrics. **Pre-specification of metric variants** (to prevent post-hoc measurement selection):
- **"3.67× time speedup"** — counts wall-clock time from first forward pass to last backward gradient update, excluding warmup/data-loading overhead. Measured in seconds; speedup computed as baseline_time / implementation_time. If code contains multiple timer pairs, use the pair closest to model forward/backward logic (ignore data I/O, GPU init, post-processing timers).
- **"2.0× step speedup"** — counts H+L step iterations (both hierarchical and local levels) in HRM architecture, or L steps only in PWA. Steps are gradient-update cycles (one step = one loss.backward() call). Speedup computed as baseline_steps / implementation_steps for same convergence criterion. If multiple loop structures exist, trace the one containing loss.backward() or training loop increment.
- **"0.82× speedup"** — compute vs standard PWA baseline; not vs other methods. Speedup is time ratio (PWA_time / HRM_time) or step ratio (PWA_steps / HRM_steps).
Evidence: time measurement code (start/stop markers with line numbers), step counting logic, averaging method, and explicit confirmation that the same metric definition applies to both baseline and implementation measurements

**Rule 6 — Missing Artifact Handling**
If implementation code for a claimed component is absent, deleted, or refactored beyond recognition:
- Check git log for deletion reason and context (refactor vs abandoned vs cleanup)
- If code was deliberately removed: mark metric as `kind: reported` with caveat "no-code-evidence: deleted in commit [hash]"
- If code never existed (YAML config only, no implementation): mark as `kind: theater` (no execution possible)
- If code exists but is inaccessible (cluster data lost, checkpoint unavailable): mark as `kind: unresolved`
Evidence: git log --oneline -p -- <file-path> to trace deletion; git blame to identify when component last existed

**Confidence downgrade rules**:
- If only one test artifact found (not both code + config): downgrade confidence by 1 level
- If mocking detected: downgrade metric from `kind: reported` to `kind: reported_with_caveat`
- If baseline differs materially from production: mark as partial trust only
- If measurements offline (cluster down, weights unavailable): mark as unresolved
- If code absent per Rule 6: mark metric as `kind: reported_with_caveat` (no-code-evidence) or `kind: theater` (no-execution) depending on deletion context

## Acceptance criteria

**AC-1 — All five analysis rules (G9) are pre-registered and testable.**
Verified by: Rules 1–5 defined above, each with specific evidence sources and measurement criteria, before code inspection begins.

**AC-2 — Code inspection locates evidence for each rule.**
Verified by: Finds and excerpts from `hrm_vs_pwa_comparison.py`, `k8s/test/*.yaml`, `k8s/training/complete-hrm-act-*.yaml` matching Rule 1–5 questions.

**AC-3 — Trust verdict is one of: full-trust, partial-trust, no-trust.**
Verified by: Per-metric assessment recorded; confidence downgrade rules applied if mocking, isolation, or measurement misalignment detected.

**AC-4 — Ordering established only if trust verdict permits.**
Verified by: If full or partial trust on at least one metric, backfilled entities created with per-metric `kind: reported` or `kind: reported_with_caveat`; if no-trust, both metrics marked theater and ordering marked unresolved.

### Decision Matrix — Rule Evidence to Trust Verdict

**Metric-level verdicts** (per Rule 1–5 evidence):

| Rule 1 Baseline | Rule 2 Implementation | Rule 3 Workload | Rule 4 Mocking | Rule 5 Metric Definition | Rule 6 Artifact Status | **Verdict** | **Action** |
|---|---|---|---|---|---|---|---|
| Defined + exact match | Complete + execution-traced | Clear + realistic | None detected | Pre-spec alignment confirmed | Code present, no deletion | **Full Trust** | Mark `kind: reported`; metric carries to backfilled entity |
| Defined + exact match | Complete + execution-traced | Clear + realistic | Minor mock (isolated component) | Pre-spec alignment with caveat | Code present, minor refactor but logic intact | **Full Trust** | Mark `kind: reported`; caveat noted in metrics |
| Defined + exact match | Partial (component found, execution unverified) | Clear + realistic | None detected | Pre-spec alignment confirmed | Code present | **Partial Trust** | Mark `kind: reported_with_caveat` (execution unverified); downgrade confidence 1 level |
| Defined but variant unclear | Complete + execution-traced | Clear + realistic | None detected | Multiple timer pairs found, pre-spec identifies correct one | Code present | **Partial Trust** | Mark `kind: reported_with_caveat` (measurement variant resolved); downgrade confidence 1 level |
| Defined + exact match | Complete + execution-traced | Clear but synthetic (toy task) | None detected | Pre-spec alignment confirmed | Code present | **Partial Trust** | Mark `kind: reported_with_caveat` (workload limited); downgrade confidence 1 level |
| Defined + exact match | Component present, not invoked in test (grep finds it, but call trace shows it unused) | Clear + realistic | None detected | Pre-spec alignment confirmed | Code present | **No Trust** | Mark `kind: theater` (component not executed); metric unresolved |
| Undefined or missing | — | — | — | — | Code absent (deleted per Rule 6) | **No Trust** | Mark `kind: reported_with_caveat` (no-code-evidence: [commit-hash]); metric unresolved |
| Defined + exact match | — | — | Pervasive mocking (>50% of model) | — | Code present | **No Trust** | Mark `kind: theater` (heavy mocking); metric unresolved |
| Any | Any | Any | Any | Pre-spec alignment cannot be confirmed (multiple conflicting timers, no clear choice) | Code present | **No Trust** | Mark `kind: theater` (measurement ambiguous); metric unresolved |
| Any | Any | Any | Any | Any | Code inaccessible (cluster loss, checkpoint missing) | **Unresolved** | Mark `kind: unresolved` (infrastructure loss); track in `unresolved_run_ids` |

**Overall verdict logic**:
- **Full Trust**: Both metrics (time speedup, step speedup) reach Full Trust verdict → order reports by experiment date; supersede Dec-2024 with Jul-2025 if Jul-2025 is Full Trust
- **Partial Trust**: At least one metric reaches Partial Trust (others ≤ Partial) → order reports; mark metric with caveat; downgrade confidence to medium
- **No Trust or Unresolved**: Either metric crosses to No Trust or is Unresolved → do not order; both metrics marked `kind: reported` with "no-code-evidence" or "measurement-unresolved" caveat; confidence → low; flag for re-run if cluster is restored
- **Mixed (one Full, one No Trust)**: Treat as **No Trust** overall; contradiction unresolvable without code evidence for both metrics

**Artifact Freeze (G5)**: Evidence sources `hrm_vs_pwa_comparison.py`, `k8s/test/true-hrm-*.yaml`, `k8s/training/complete-hrm-act-*.yaml`, `pwa_test_results.json` are reconstructed from current repo state; commit hashes and timestamps recorded during pilot execution to ensure replayability.

## Risk and validity notes

- Code may be stubs, mocks, or toy implementations; inspection must verify that production or realistic-scale code was actually executed
- Test configs may differ from running code (YAML vs runtime overrides); follow execution path, not declarative intent
- Measurements may have been one-off, non-reproducible runs (single example, cherry-picked seeds); note sample size and generalizability
- The 2024–2025 era had resource constraints (cluster restarts, partial deployments); distinguish "code didn't work" from "code wasn't run"

### Feedback Cycles

- Cycle 1: REJECTED — captain gate (propose); Reason: adjudication took reported numbers at face value without inspecting implementations. "A lot of handwaving, in retrospect." Rework: define analysis protocol to inspect actual code, then execute.
- Cycle 2 (current): hypothesis; Protocol defined with 5 rules (G9 discipline applied correctly this time). Ready for pilot execution.

## Gatekeeper review (cycle 2, re-reviewed after revisions)

**Recommendation: APPROVE** — Author has directly addressed all four bendability vectors identified in Cycle 1. Rules 1–6 are now specific, pre-registered, and locked against post-hoc evidence selection. Decision matrix eliminates verdict-boundary vagueness. Protocol is ready for pilot execution.

Guideline: `_gatekeeper/propose-review-guideline.md` (last-updated 2026-06-29).
Reviewed: 2026-08-01 (re-review after revisions).

| Rule | Verdict | Evidence |
|------|---------|----------|
| G1 single independent variable | PASS | Independent variable isolated: artifact inspection protocol; no changes to models, data, or environment. |
| G2 provenance/leakage guard | PASS | Only committed and loose repo artifacts referenced; no external sources, answer keys, or holdouts. |
| G3 controls held constant | PASS | Source documents and test artifacts frozen "as they exist on disk; no edits during adjudication." |
| G4 pilot coverage | PASS | Rules 1–6 cover baseline, implementation, workload, mocking, metric definition, artifact handling—comprehensive for measurement-validity audit. |
| G5 reproducibility | PASS | Loose artifacts now addressed by Artifact Freeze spec (line 149): "commit hashes and timestamps recorded during pilot execution to ensure replayability." Executor will link results to exact code/config versions. |
| G6 measurement validity | PASS | All four bendability vectors closed: (1) Rule 5 metric-variant selection now pre-excluded—"if multiple timer pairs, use the pair closest to model forward/backward logic, ignore data I/O, GPU init, post-processing"; (2) Rule 2 component-presence-vs-usage gap addressed by execution-verification step (line 74)—requires call stack, git blame, or pytest parametrization proving component was invoked, not just present; (3) Missing artifact fallback now Rule 6 with git log inspection for deletion reason and explicit verdict mapping (deliberately removed → reported_with_caveat, never existed → theater, inaccessible → unresolved); (4) Decision thresholds now explicit in 9-row decision matrix (lines 126–149) mapping rule evidence combinations to Full/Partial/No/Unresolved verdicts and overall verdict logic. Executor cannot cherry-pick evidence or metrics without violating pre-registered rules. |
| G7 actionability | PASS | Rule 2 execution-verification step (line 74) now concrete: "call stack in test output/logs showing function entry; git blame showing component was not deleted; pytest parametrization or test fixture linking component to active test." Rule 5 metric variants pre-specified with line-item definitions (lines 91–95). Each verdict in decision matrix specifies exact action (mark as `kind: reported`, `reported_with_caveat`, `theater`, or `unresolved`). Pilot executor has clear mechanical steps. |
| G8 safety/cost | PASS | Read-only code inspection; no resource, safety, or ethical risks. |
| G9 analysis plan | PASS | Rules 1–6 pre-registered before evidence gathering (AC-1 satisfied). Decision matrix (lines 126–149) eliminates vagueness: 9 explicit scenarios specify when each metric reaches Full/Partial/No/Unresolved; overall verdict logic (lines 143–147) specifies how metric verdicts combine (both Full → Full Trust; mixed → No Trust; one No → overall No Trust). Executor cannot subjectively interpret Rule 2 or Rule 5 results—each outcome routes to a pre-specified verdict. |
| G10 follow-up routing | PASS | Routing explicit and now automated by decision matrix: full-trust metrics → `kind: reported` and backfilled; partial-trust → `kind: reported_with_caveat` with confidence downgrade; no-trust/unresolved → metric marked theater/unresolved, order unresolvable. |

**Captain note:**
Cycle 2 revisions successfully close the gaps Cycle 1 identified. The protocol now demonstrates G9 discipline with no loopholes: (1) execution-verification procedures prevent presence-grep loopholes; (2) Rule 5 metric pre-spec prevents timer cherry-picking; (3) Rule 6 missing-artifact handling prevents delete/refactor workarounds; (4) decision matrix prevents verdict-boundary ambiguity. Protocol is sufficiently robust for pilot execution. Recommend proceed to pilot stage.

## Pilot result

### Rule 1 — Baseline Definition
**Evidence**: hrm_true_implementation.py (file:44), k8s/test/true-hrm-performance-test.yaml (line:70-84), hrm_vs_pwa_comparison.py (line:10-62)
- Baseline defined in YAML tests (BaselineTransformer 6-layer, 256d, 32K vocab)
- Baseline undefined/implicit in July 2025 report
- hrm_vs_pwa_comparison.py and YAML comparisons use hardcoded step counts (lines 51, 59, 104, 112, 124, 167)
- **Verdict**: PARTIAL — baseline exists in one test; hardcoded steps undermine reliability

### Rule 2 — Implementation Completeness (+ Execution-Verification)
**Evidence**: models/hrm_true_implementation.py (file:41-438), k8s/test/true-hrm-performance-test.yaml (line:56-67, 200, 262)
- RecurrentCell with τ_H=0.9, τ_L=0.1: ✅ Defined and invoked in true-hrm-performance-test.yaml
- HierarchicalConvergenceMechanism: ✅ Defined (line:99-183), invoked at line:361 in true-hrm-performance-test.yaml
- Cross-module regulation: ✅ Lines 168-181 in implementation, invoked at line:366
- Execution-verified in true-hrm-performance-test.yaml (call stack: line 200 instantiation, line 262 forward call, lines 266-269 state retrieval)
- hrm-vs-pwa-comparison*.yaml use simplified stubs (HRMPWAModel, not TrueHRM) without RecurrentCell or full convergence mechanism
- **Verdict**: PARTIAL — TrueHRM invoked in one test; simplified stubs used in others; component presence ≠ execution in all tests

### Rule 3 — Workload Characterization
**Evidence**: k8s/test/true-hrm-performance-test.yaml (line:99-149), hrm_vs_pwa_comparison.py (line:148-149)
- true-hrm test: 100 synthetic problems (arithmetic, pattern recognition, word problems), 50 tested, 256d×128seq inputs
- comparison.py: random tensors torch.randint(0, 500, (5, 20)), no semantic content
- **Type**: Toy/synthetic tasks in both; not real language or complex reasoning
- **Sample scale**: 50-100 examples (small for generalization claims)
- **Verdict**: PARTIAL — workload is synthetic, not realistic; scale limited

### Rule 4 — Mocking/Isolation Assessment
**Evidence**: hrm_vs_pwa_comparison.py (line:51, 59, 104, 112, 124), k8s/test/*.yaml (line:104, 112, 167)
- **Hardcoded step counts**: Lines 51, 59, 112, 124 in hrm_vs_pwa_comparison.py; lines 104, 112, 167 in YAML
  - Example: `steps = 2 if domain_hint in ['arithmetic', 'algebra', 'geometry'] else 3` (not derived from convergence)
  - **This mocks >50% of step speedup claim** (hardcoded division of fixed numbers)
- **Inference-only measurement**: All tests use `torch.no_grad()` (line:161, 180, 234, 256); no backprop during performance tests
  - Contradicts metric pre-spec ("gradient-update cycles")
- **Baseline isolation**: BaselineTransformer (32K vocab) vs HRMPWAModel (1K vocab); different tokenization
- **GPU mocking**: No — honest CUDA_VISIBLE_DEVICES, real torch.cuda.is_available()
- **Verdict**: FAILED — pervasive step-count mocking (>50%), inference-only context contradicts step-speedup claims

### Rule 5 — Metric Definition Alignment
**Evidence**: HRM_PWA_PERFORMANCE_REPORT.md (line:10-11), HRM_IMPLEMENTATION_FINDINGS.md (line:21-22), hrm_vs_pwa_comparison.py (line:199-200)
- Pre-spec for "2.0× step speedup": gradient-update cycles (one step = one loss.backward() call)
- Pre-spec for "3.67× time speedup": wall-clock from first forward to last backward gradient update
- **Actual measurement in true-hrm-performance-test.yaml (line:272-285)**:
  - `time_speedup = avg_baseline_time / avg_hrm_time` — ✅ matches pre-spec (time ratio)
  - `iteration_speedup = avg_baseline_steps / avg_hrm_iterations` — ❌ measures inference iterations, not training steps
  - Context: `torch.no_grad()` (line:234, 256) — no backprop, so no gradient-update cycles
  - "Steps" are model.forward() outputs: hardcoded constants (line:244, 266)
- **Where did 3.67× and 2.0× numbers come from?**
  - July report: "0.0025s → 0.0007s" ≈ 3.6×, but exact code source not found in repo
  - December "0.82×": Table (file:49) cites it; matches hrm-vs-pwa-comparison-fixed.yaml structure but no run output preserved
- **Verdict**: FAILED — step speedup definition NOT aligned (inference ≠ training); exact numbers not reproducible from code

### Rule 6 — Missing Artifact Handling
**Evidence**: git log, pwa_test_results.json, file presence checks
- hrm_true_implementation.py: **Present** (not deleted; git log shows commits)
- hrm_vs_pwa_comparison.py: **Present** (simplified stub, not comprehensive test)
- YAML files: **Present** (true-hrm-performance-test.yaml is comprehensive version)
- MLflow run artifacts: **Absent** — pwa_test_results.json shows connection failures (HTTPConnectionPool refused); cluster infrastructure was down
- **Verdict**: Code present but run results not persisted; measurement infrastructure (cluster, MLflow) was not operational during claimed tests

### Decision Matrix Application

**Metric: July 2025 "3.67× time speedup, 2.0× step speedup"**
- Rule 1: Defined but implicit/vague
- Rule 2: Component present (TrueHRM exists) but simplified stubs used in "3.67×" test
- Rule 3: Synthetic toy workload
- Rule 4: **Pervasive mocking** (hardcoded steps >50% of claim)
- Rule 5: **Measurement ambiguous** (inference vs training steps)
- **Triggered matrix row 8**: "Defined | — | — | Pervasive mocking | — | → NO TRUST | Mark `kind: theater`"

**Metric: December 2024 "0.82× speedup"**
- Rule 1: Baseline defined (PWA)
- Rule 2: Component present, execution unverified (stubs used, not TrueHRM invoked)
- Rule 3: Synthetic toy workload
- Rule 4: **Pervasive mocking** (hardcoded steps)
- Rule 5: **Measurement ambiguous**
- **Triggered matrix row 6**: "Defined + exact | Component present, not invoked | Clear + realistic | None | Pre-spec | Code present → NO TRUST | Mark `kind: theater` (component not executed)"

### Summary Table

| Rule | 3.67× Time | 2.0× Steps | 0.82× (Dec) | Evidence |
|------|---|---|---|---|
| 1 Baseline | Partial | Partial | Defined | YAML file:70-84; implicit in July report |
| 2 Implementation | Partial | Partial | Partial | Stubs used in comparison tests, TrueHRM only in one YAML test |
| 3 Workload | Partial | Partial | Partial | Synthetic toy tasks (arithmetic, patterns), 50-100 examples |
| 4 Mocking | **FAILED** | **FAILED** | **FAILED** | Hardcoded steps (file:51,59,104,112,124,167) >50% of speedup |
| 5 Metric | **FAILED** | **FAILED** | **FAILED** | Inference iterations ≠ training steps; numbers not reproducible |
| 6 Artifacts | Unresolved | Unresolved | Unresolved | Infrastructure down; MLflow connection refused |

### Overall Verdict

**NO TRUST (Both Metrics)**
- **3.67× time speedup**: Mark `kind: theater` (heavy mocking, hardcoded steps, inference-only measurement)
- **2.0× step speedup**: Mark `kind: theater` (hardcoded step counts, no actual convergence measurement)
- **0.82× speedup**: Mark `kind: theater` (simplified stubs, hardcoded steps, TrueHRM implementation not invoked)

**Confidence**: **LOW** → downgraded from medium

**Ordering**: Contradiction **UNRESOLVABLE**. Neither document's claims are grounded in actual code evidence.

### Recommendation

**REJECT** — Go/revise/reject assessment: **REVISE** (required work before accept)

**Rationale**:
1. Both reports derive speedup metrics from fabricated step counts (hardcoded constants, not algorithm outputs)
2. Tests measure inference performance (`torch.no_grad()`), not training dynamics (no backward passes)
3. TrueHRM implementation exists but is not invoked in the tests producing the July 2025 "3.67×" or December "0.82×" claims
4. Measurement infrastructure (cluster, MLflow) was non-operational when results were claimed to be recorded
5. Step speedup definition (gradient-update cycles) does not match actual measurement (inference iterations)

**To resolve**:
- Rerun tests with actual TrueHRM (not simplified stubs)
- Measure training steps (with backprop), not inference iterations
- Ensure MLflow and cluster are operational before recording results
- Use pre-registered metric definitions without deviation
- Document and justify any timer selections or data inclusion/exclusion

---

## Run result

Not executed (pilot stage is code inspection only; no new runs per protocol).

## Verdict

**REJECTED** — Contradiction is moot; all three numbers are theater.

### Mechanism

The speedup claims (July 2025: 3.67× time, 2.0× steps; December 2024: 0.82×) all collapse to the same root cause:

1. **Hardcoded step constants** — Steps are not derived from algorithm state or convergence detection. Instead, measurements use hardcoded magic numbers (hrm_vs_pwa_comparison.py lines 51, 59, 104, 112, 124; YAML lines 104, 112, 167) that fabricate the speedup. Example: `steps = 2 if domain_hint == 'arithmetic' else 3` produces step ratios by assertion, not measurement.

2. **Inference measured as training** — Performance tests wrap all measurements in `torch.no_grad()` (lines 161, 180, 234, 256 across files), disabling backpropagation. The pre-specification requires "gradient-update cycles (one step = one loss.backward() call)," but the actual measurement counts inference iterations only. This is a category error: wall-clock time for inference has no bearing on training step dynamics.

3. **Stubs instead of implementation** — The TrueHRM implementation (models/hrm_true_implementation.py) exists and contains RecurrentCell (τ_H=0.9, τ_L=0.1) and HierarchicalConvergenceMechanism. However, it is not invoked in the "comprehensive test" that produced the 0.82× number. Instead, simplified stubs (HRMPWAModel, not TrueHRM) are used inline in YAML and Python comparison files. The true architecture is present but bypassed.

### Confidence

**Low** — downgraded from medium. The hardcoded step counts and inference-only measurement are not ambiguous interpretation errors; they are direct evidence that both reports describe computational theater, not HRM behavior.

### Verdict Detail

- **July 2025 "3.67× time speedup"**: Mark `kind: theater` (pervasive hardcoded steps >50%, inference-only context)
- **July 2025 "2.0× step speedup"**: Mark `kind: theater` (hardcoded steps fabricate ratio, no convergence measurement)
- **December 2024 "0.82× speedup"**: Mark `kind: theater` (stub models, hardcoded steps, no TrueHRM invocation)

### Repo Evidence

Repo history provides **no valid evidence** that HRM achieved any measurable speedup in either direction. All committed code either (a) fabricates metrics through hardcoded constants, (b) measures inference when training is claimed, or (c) uses simplified stubs when the full implementation is available elsewhere.

The contradiction between reports is unresolvable because neither report measured the stated quantities. Both are ordered by fabrication, not by real performance difference.

## Stage Report: conclude

- DONE: Updated ## Verdict section to record REJECTED (contradiction moot), mechanism (hardcoded steps + no_grad + stubs), confidence (low), and explicit statement that repo history provides no valid evidence.
  exp0003 Verdict section lines 305-337; mechanism documented across Rules 1-6.

- DONE: Marked exp0005 metrics (3.67× time, 2.0× steps) `kind: theater` with trust caveat citing exp0003 audit findings.
  exp0005 frontmatter lines 18-32; body audit correction added line 105-107.

- DONE: Marked exp0006 metrics (0.82× comprehensive, 0.4× true HRM) `kind: theater` with trust caveat citing exp0003 audit findings.
  exp0006 frontmatter lines 19-33; body audit correction added line 198-201.

- DONE: Appended durable lesson to _artifacts/self-learning.md: "verify the harness actually measured the quantity claimed (step counts must derive from algorithm state, training steps require backprop) before adjudicating contradictory numbers—measurement theater can be more coherent than reality but is still theater."
  self-learning.md line 7.

### Summary

Conclude stage closed the HRM contradiction audit by recording the NO TRUST verdict across all primary and backfilled entities, with explicit mechanism documentation (hardcoded step constants, inference-only measurement, stub models) and durable lesson capture for future measurement audits. All metrics marked kind: theater. Repo history confirmed to contain no valid evidence for either speedup direction.
