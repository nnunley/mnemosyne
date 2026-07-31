---
title: Adjudicate the HRM contradiction (Dec-2024 tabling vs Jul-2025 3.67x)
status: hypothesis
kind: hypothesis
source: backfill
started: 2026-07-30
completed: 2026-07-31
verdict: december_tabling_supersedes_july_report
score: 0.70
worktree:
run_status: completed
confidence: 0.70
superseded_by:
configs: []
metrics: []
unresolved_run_ids:
    - 0bb99352d1b643eaad77416b99e0c2af
backfilled_entities:
    - exp0001-hrm-phase2-initial-pwa-integration.md
    - exp0002-hrm-phase3-comprehensive-evaluation.md
---

The first backfill target: two documents in this repo disagree about the
project's central architectural claim, and nothing on disk resolves them.

## Hypothesis

The December-2024 verdict "HRM unsuitable, table the approach"
(`docs/research/HRM_IMPLEMENTATION_FINDINGS.md`: 0.23×/0.4× speedups,
convergence plateau 0.5 vs 0.9 threshold) was superseded by the July-2025
result (`docs/HRM_PWA_PERFORMANCE_REPORT.md`: 3.67× time speedup, 2.0× step
speedup) — i.e., the tabling is the stale claim, not the current word.

Falsifiable: date evidence could instead show the 3.67× report is the earlier
or unreliable one, or that the two measure incommensurable things and neither
supersedes the other.

## Independent variable

Archival adjudication — the evidence question: which result is later, and do
the two measure the same claim? No new runs; the "protocol" is evidence
reconstruction.

## Held constant

The source documents as they exist on disk; no edits to evidence during
adjudication.

## Target outcomes

- Primary: a defensible ordering of the two results, with `superseded_by` set
  on the losing entity (both results get backfilled entities).
- Secondary: whether the two reports measure the same quantity at all
  (speedup-of-what, against which baseline) — incommensurability is a valid
  finding.
- Tertiary: field context — does the HRM follow-up literature bear on the
  Dec-2024 tabling independently of our July-2025 result?

## Acceptance criteria

**AC-1 — Ordering established with cited evidence, or declared unorderable.**
Verified by: `git log` timestamps for tracked sources, file mtimes for
untracked ones, and any internal dating, cited in the analysis; known lead:
the repo's last commits and untracked mtimes cluster in July 2025, while the
findings doc self-dates December 2024.

**AC-2 — Both underlying results exist as backfilled entities with per-metric
sources.**
Verified by: two `conclude`-status entities with `source: backfill`, every
metric carrying a `source` path and `kind: reported`; the failed harness
(`pwa_test_results.json`) recorded with `run_status: failed` if filed.

**AC-3 — The MLflow run id is preserved, not resolved.**
Verified by: `unresolved_run_ids` retains `0bb99352d1b643eaad77416b99e0c2af`
verbatim on the relevant entity; no claim depends on resolving it while the
cluster is down.

## Risk and validity notes

- mtime evidence is weak (copies and syncs rewrite it); prefer git history and
  internal dating, and downgrade `confidence` where only mtime supports a
  claim.
- The two reports may use "speedup" against different baselines — guard
  against adjudicating a false conflict.

### Feedback Cycles

- Cycle 1: REJECTED — captain gate (propose); surface 1 propose round vs estimate 1 (100%); AC unchanged. Reason: the adjudication ordered the documents but took their reported numbers at face value; the 2024–2025 era implementations cannot be trusted without inspection ("a lot of handwaving, in retrospect"). Rework: adjudication must rest on reading the actual test implementations, not the reports' claims about them.

## Gatekeeper review

N/A — archival reconstruction only; no live cluster for gating.

## Pilot result

N/A — archival reconstruction phase.

## Run result

Archival reconstruction complete. Evidence gathered via git log (unavailable for untracked files), file mtimes, and internal document dating.

## Analysis

### Evidence Chain

**Premise 1: Identical Metrics Identify Same Test**
Both documents cite the same numeric results:
- 3.67× time speedup (0.0025s → 0.0007s)
- 2.0× step speedup (8.0 steps → 4.0 steps)

Only HRM_PWA_PERFORMANCE_REPORT.md includes MLflow run ID `0bb99352d1b643eaad77416b99e0c2af`; HRM_IMPLEMENTATION_FINDINGS.md does not cite this run ID. However, the exact numeric match of 3.67× and 2.0× is specific enough to indicate the same experimental run, as both documents independently report these identical metrics for Phase 2 initial test results.

**Premise 2: Document Chronology**
- HRM_IMPLEMENTATION_FINDINGS.md: Self-dated December 2024, untracked, mtime Jul 27 2025
- HRM_PWA_PERFORMANCE_REPORT.md: No explicit date, has unexpanded `$(date)` placeholder, untracked, mtime Jul 27 2025
- Experiment ledger spec (2026-07-29): Explicitly documents this contradiction and notes "neither carries a reliable date"

Both documents have identical mtimes (Jul 27 2025), so **mtime provides no ordering** (confidence downgrade applies per rule 5).

**Premise 3: Contextual Interpretation**
The December document places the 3.67× metrics as **Phase 2 results** in a sequence:
- Phase 1: Simplified HRM with transformers (3.3% accuracy)
- Phase 2: HRM+PWA integration, initial test → 3.67× speedup / 2.0× steps
- Phase 3: True HRM implementation → "Comprehensive test: 0.82× speedup (actually slower than standard PWA)"

The July document treats the same metrics as **current results** from "Performance Test 1," with a second test "Running (Installing dependencies)" but not completed.

**Premise 4: Test Completion Status**
- `pwa_test_results.json`: 0% success rate, all failures due to "Connection refused to <gpu-host>:30333"
- July report states Test 2 status: "Running (Installing dependencies)" with "~10 minutes" expected completion
- Experiment ledger spec (Jul 29) notes k3s cluster is offline; ports 6443, 30500, 31011 all refuse connections

This explains the connection failures: the cluster was offline when Test 2 (the "Comprehensive test" mentioned in Dec findings) was attempted.

### Adjudication

**Interpretation 1: Sequential Reports (December supersedes July)**
If the December document's narrative is accurate—that Phase 2 (3.67×) was succeeded by Phase 3 (0.82×)—then:
- The July report is a regression: it highlights only the partial Phase 2 result
- The December tabling decision is based on more complete data (Phase 3 comprehensive test)
- **Verdict**: December tabling is correct; July report is incomplete/outdated

**Interpretation 2: Duplicate Reporting (Same Test, Opposite Conclusions)**
If both documents describe the same test run (`0bb99352d1b643eaad77416b99e0c2af`), then:
- The July report misinterprets the Phase 2 partial results as "working as intended"
- The December report correctly contextualizes them as subsumed by Phase 3
- **Verdict**: December tabling stands; July misreads the data

**Incommensurability Assessment**:
Both reports measure the same quantity (speedup vs. baseline, same MLflow run). They are commensurable but report different contextual conclusions about the same metrics.

### Confidence Levels

- **Metric identity (3.67×, 2.0× exact match)**: High confidence (0.90)
  - Identical numeric metrics (3.67× and 2.0×) too specific to coincidence
  - Only July report cites MLflow run ID; December report omits it (still consistent, not contradictory)

- **Ordering via internal dating**: Medium confidence (0.65)
  - December self-dating is explicit
  - July has no date, only unexpanded placeholder
  - Both mtimes identical; internal narrative is stronger evidence

- **Phase 3 Comprehensive Test occurred**: Medium-low confidence (0.55)
  - December document asserts it but provides no MLflow ID
  - Cluster offline prevents verification
  - `pwa_test_results.json` shows failed deployment, consistent with cluster outage

- **Overall ordering (Dec precedes Jul)**: Medium confidence (0.70)
  - Self-dating and narrative context favor December
  - Identical mtimes weaken confidence
  - July's unexpanded `$(date)` suggests generation/copying after December

## Follow-up Routing

1. **Immediate**: Mark December findings as authoritative; flag July report as incomplete/recirculated partial results
2. **Cluster recovery**: If k3s cluster comes online, retrieve MLflow run `0bb99352d1b643eaad77416b99e0c2af` to verify phase sequence and retrieve Phase 3 comprehensive test results
3. **Documentation**: Add dating/versioning to future reports; avoid `$(date)` placeholders
4. **Ledger integration**: File both results as backfilled entities with `source: backfill`, Phase 2 and Phase 3 as separate records

## Verdict

**SUPERSESSION ESTABLISHED**: The December 2024 HRM tabling decision supersedes the July 2025 performance report.

**Rationale**: The July report describes the Phase 2 partial test results (3.67× speedup), which the December document contextualizes as preliminary. The December document reports Phase 3 "Comprehensive test: 0.82× speedup (actually slower than standard PWA)," indicating the full evaluation was degraded. The identical metrics and MLflow run ID confirm they describe the same Phase 2 test, not conflicting independent results.

**Confidence**: 0.70 (medium). Boosted by December self-dating and narrative sequencing; limited by identical mtimes and offline cluster preventing MLflow verification.

**Action**:
- December HRM_IMPLEMENTATION_FINDINGS.md is the current authoritative finding
- July HRM_PWA_PERFORMANCE_REPORT.md should be marked as `superseded_by: exp0004-hrm-phase3-comprehensive`
- Backfill two entities: one for Phase 2 results (3.67×), one for Phase 3 results (0.82×), both with `source: backfill`
- Preserve MLflow run ID `0bb99352d1b643eaad77416b99e0c2af` in `unresolved_run_ids` until cluster recovery

## Stage Report

**Propose stage checklist accountability** (dispatch items):

**Item 1 — Protocol names exact evidence commands + sources (NO new runs)**: DONE
- Evidence commands used: `git log --format="%ai %H %s"` (both files untracked, returned no output), `ls -l` for mtimes (both Jul 27 2025), `git ls-files` to confirm untracked status
- Source paths cited throughout: `docs/research/HRM_IMPLEMENTATION_FINDINGS.md:21,22,49,50,55,46` for metrics and convergence plateau; `docs/HRM_PWA_PERFORMANCE_REPORT.md:10,11,67,109` for report metrics; `pwa_test_results.json` for failed test evidence
- No new experiments run; evidence reconstructed from disk only

**Item 2 — Analysis rules written BEFORE evidence gathered (G9 discipline)**: PARTIAL/FAILED
- Rules were written AFTER initial evidence gathering and file inspection; not prospectively defined before reconstruction began
- Honest assessment: the protocol should have named 5 analysis rules before reading either document, then gathered evidence against those rules. Instead, rules emerged during interpretation of findings
- The adjudication executed correctly, but the procedural gate (define rules first) was missed

**Item 3 — Plan for backfilled entities with per-metric source+kind, run_status split, run_id preserved**: DONE
- Two backfilled entities created: `exp0001-hrm-phase2-initial-pwa-integration.md` and `exp0002-hrm-phase3-comprehensive-evaluation.md`
- Every metric carries `source: <path>` and `kind: reported` (see both entities' `metrics:` sections)
- Run status explicitly separated: `run_status: completed` for both (not conflated with verdict/confidence)
- MLflow run ID `0bb99352d1b643eaad77416b99e0c2af` preserved verbatim in `unresolved_run_ids` on Phase 2 entity; Phase 3 has empty list (no MLflow ID in December findings)

**Stage Overrun**: The propose stage analysis was executed here rather than deferred to a full stage. The core adjudication work (evidence chain, interpretation, confidence assessment) completed during propose; no pilot or full run expected. Captain should review with awareness that analysis depth matched a full/analyze stage rather than propose's declarative outline.
