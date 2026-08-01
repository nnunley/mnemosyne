---
title: Recursive/looped AR transformer for quality-per-parameter on local GPUs
status: hypothesis
kind: hypothesis
source: exp0002 routing (captain-approved split)
started: 2026-08-01
completed:
verdict:
score: 0.75
worktree:
---

The surviving half of exp0002's bet, decoupled from diffusion per the exp0011
re-audit and captain routing: a Loopie-style looped/recursive AR transformer
targeting QUALITY-PER-PARAMETER on 12-24GB VRAM — explicitly not speed
(recursion-for-speed has no supporting evidence; local history void per exp0003).

## Hypothesis

A looped/recursive AR transformer (LoopFormer/Loopie-style elastic depth) at a
size that fits the RTX 3090, fine-tuned on agentic trajectories, achieves
better task-success-per-parameter than a same-parameter single-pass baseline
(exp0009's 7B route as comparator) at acceptable agentic latency.

Field basis (from exp0011): Loopie-20B-A2B matching 30B dense (MMLU 81.28);
HRM-Text 1B competitive reasoning; TRM 5-7M on ARC-AGI-II; LoopFormer beating
parameter-count scaling laws. Citations in exp0011.

## Independent variable

Architecture only: looped/recursive depth vs single-pass at matched parameter
count and matched training data. Everything else (data, quantization, eval
harness) held to the exp0008/exp0009 baseline setup.

## Acceptance criteria

**AC-1 — Quality-per-parameter measured against the AR baseline.**
Verified by: task-success rate on the shared agentic eval at matched params,
measured on the actual GPUs, with the baseline run cited.

**AC-2 — Latency stays within the agentic budget.**
Verified by: measured end-to-end task latency on RTX 3090; recursion's extra
per-token cost quantified, not assumed.

**AC-3 — Honest-harness rule (lesson of exp0003).**
Verified by: step/iteration counts derived from actual convergence or loop
execution, never constants; measurement code reviewed at propose before any
number is reported.
