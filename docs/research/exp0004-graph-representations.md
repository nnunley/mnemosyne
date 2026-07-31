---
title: Graph representations and GNNs in the agentic core
status: concept
kind: concept
source: commission seed
started: 2026-07-30
completed:
verdict:
score: 0.5
worktree:
---

A candidate direction under exp0001: structured reasoning via graphs rather
than (or alongside) dense transformer depth.

## Direction

Do graph representations — GNN layers, graph tokenization, graph-structured
memory or retrieval — give a small agentic core structured-reasoning
capability that dense transformers at this scale lack?

**Rationale (dated 2026-07):** two distinct payoff routes, which ideation must
keep separate:

1. **Inside the model** — GNN/graph hybrids with LLMs or diffusion LMs
   (graph-conditioned generation, graph tokenization, neural algorithmic
   reasoning lines).
2. **Around the model** — graph structure in the agent loop itself: tool and
   dependency DAGs, multi-agent topologies, graph-structured memory and
   retrieval. Agentic driving is itself a graph problem, so this route may pay
   off without touching the base architecture.

**Affinity:** the repo's Titans memory work is a sibling idea (structured
memory); the survey should note where they meet.

**Survey before spend:** ideation opens with a literature survey — what exists
for GNN×LLM and graph×diffusion integration, what has shipped versus remains
speculative, and what is runnable on 12–24GB VRAM.

## Acceptance criteria

**AC-1 — Survey artifact with named papers per route.**
Verified by: a survey (entity body or folder artifact) listing the papers
considered for each of the two routes, with venue/year and a
runnable-at-this-scale judgment each.

**AC-2 — Route hypotheses are separated.**
Verified by: any hypothesis generated from this concept declares which route
it tests; no hypothesis mixes an inside-the-model and an around-the-model
intervention.
