---
title: Adjudicate the HRM contradiction (Dec-2024 tabling vs Jul-2025 3.67x)
status: propose
kind: hypothesis
source: backfill
started: 2026-07-30
completed:
verdict:
score: 0.8
worktree:
run_status:
confidence:
superseded_by:
configs: []
metrics: []
unresolved_run_ids:
    - 0bb99352d1b643eaad77416b99e0c2af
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

## Gatekeeper review

## Pilot result

## Run result

## Analysis

## Follow-up Routing

## Verdict
