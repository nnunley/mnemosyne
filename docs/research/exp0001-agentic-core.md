---
title: A trustworthy, fast core agentic LLM on local hardware
status: ideate
kind: concept
source: commission seed
started: 2026-07-30
completed:
verdict:
score: 0.9
worktree:
---

The root direction: everything else in this workflow serves it.

## Direction

Develop a core agentic LLM that runs on <gpu-host> (RTX 4070 Ti 12GB + RTX 3090
24GB), trustworthy enough to drive both purpose-built and off-the-shelf models,
at response latencies where multi-step agentic work actually completes.

**Rationale (dated 2026-07):** local control, no per-token API costs, and the
hardware already exists. The open question is the route: a bespoke architecture
(see exp0002), an off-the-shelf model fine-tuned for driving, or a hybrid.

**Premise needing re-audit before ideation commits to a route:** the 2024
assumption that agentic/long-horizon training data is scarce. Strong datasets
for long-horizon and agentic behavior now exist; their availability makes
"fine-tune something existing on agentic trajectories" a serious rival to any
bespoke architecture. Ideation must survey what exists (datasets, licenses,
sizes, trainability on 12–24GB) and weigh candidates against that landscape.

**Constraints:** 12GB + 24GB VRAM ceilings; local-only serving; latency budget
set by "an agent loop a human will actually wait for"; k3s currently down
(<gpu-host> = <lan-host>, SSH up).

**End-value anchor for every child hypothesis:** measured tok/s and end-to-end
task latency on the actual GPUs, and driving reliability (tool-call /
dispatch correctness) — before any quality proxy like perplexity.

## Acceptance criteria

**AC-1 — Ideation produces 2–5 route hypotheses, each falsifiable.**
Verified by: hypothesis entities exist under this workflow citing exp0001,
each with one independent variable and end-value-anchored acceptance criteria.

**AC-2 — The data-scarcity premise is re-audited.**
Verified by: a survey artifact (entity body or folder artifact) naming the
current agentic/long-horizon datasets considered, with sources; the route
hypotheses cite it.
