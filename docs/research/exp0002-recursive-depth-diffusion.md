---
title: Recursive-depth diffusion LM as the agentic core candidate
status: concept
kind: concept
source: commission seed
started: 2026-07-30
completed:
verdict:
score: 0.7
worktree:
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

**AC-2 — Ideation links the backfilled verdicts.**
Verified by: this concept's `expanded` body cites the relevant backfilled
entities (HRM, SEDD, Mercury, Titans) so the branch history is navigable.
