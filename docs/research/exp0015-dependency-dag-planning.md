---
title: Explicit dependency DAGs improve multi-step agent planning
status: propose
kind: hypothesis
source: exp0004 ideate
started: 2026-08-01
completed:
verdict:
score:
worktree:
---

**Concept:** exp0004 — Graph representations and GNNs in the agentic core

**Route:** Around-the-model (agent-loop graph structure)

An agentic core that explicitly models tool/action dependencies as a directed acyclic graph (DAG) can solve multi-step planning problems more reliably than a baseline agent with a flat action space. DAG structure makes dependencies explicit, enabling better error recovery, constraint satisfaction, and generalization to novel action combinations.

## Hypothesis

Most multi-step reasoning tasks have implicit or explicit constraint structure: some actions must precede others, some are optional, some are mutually exclusive. By making this structure explicit (as a DAG of action dependencies), an agent can:
- **Prune infeasible action sequences early**, reducing search depth and inference cost
- **Recover from errors**, backtracking to the last valid action rather than restarting
- **Generalize better** to longer or novel task instances (compositionality)

A DAG-aware planning agent should achieve ≥15% absolute improvement in task success rate vs. flat-action baseline on multi-step planning benchmarks.

## Independent Variable

**DAG representation in planning:** Does explicitly representing action dependencies as a DAG improve planning reliability vs. a flat action space with the same total action vocabulary?

The variable being tested is: does DAG structure reduce planning errors and improve generalization to longer/novel plans?

## Held Constant

- Model backbone: same 7-13B LLM for both baseline and treatment
- Hardware: 12-24GB VRAM
- Task domain: multi-step planning (tools, workflows, instruction execution)
- Action vocabulary: same set of primitives in both versions (only structure differs)

## Target Outcomes

1. **Primary Outcome**: An agentic implementation that accepts action DAGs at planning time and uses them to constrain/guide the LLM's action selection. Demonstrated on ≥2 multi-step planning benchmarks (e.g., tool-use tasks, workflow scheduling) with ≥15% success-rate improvement vs. baseline.

2. **Secondary Outcome**: Cost analysis (inference tokens, wall-clock time, backtrack count) showing whether DAG structure adds acceptable overhead.

## Acceptance Criteria

- **AC-1 — DAG-aware planner is implemented**: Code at `src/agents/dag_planner.py` (or similar) accepts an action DAG and uses it to constrain the LLM's sampling or beam search. Planner can execute a multi-step plan on test problems without crashing.
  - Falsifiable by: running the planner on sample tasks and confirming valid action sequences are produced.

- **AC-2 — Baseline (flat) and treatment (DAG) agents are evaluated on same benchmarks**: Both agents run on ≥2 multi-step planning benchmarks (e.g., 100+ test instances each). Results logged to MLflow with per-task success/failure metrics.
  - Falsifiable by: checking MLflow results and confirming both agents have comparable attempt counts.

- **AC-3 — DAG version achieves ≥15% improvement in success rate**: On held-out test instances, the DAG planner completes ≥15% more tasks successfully (end-to-end) vs. flat baseline, controlling for inference budget (tokens used).
  - Falsifiable by: computing success rate as (completed tasks / total tasks) for each agent.

## Risk and Validity Notes

- **DAG construction risk**: If the DAGs are hand-coded per task, the hypothesis only tests whether the LLM can follow structure, not whether structure generalizes. Ideally, DAGs should be inferred or provided by a separate system.

- **Baseline strength**: The flat baseline must be given equal training and inference budget (tokens, time). If the DAG version simply uses more tokens, improvement could be purely from scale rather than structure.

- **Generalization risk**: This hypothesis measures performance on training task types. It does not test whether DAG structure generalizes to entirely new task domains or whether relearning is required.

- **Overhead**: DAG constraints might actually slow inference (more filtering/validation per step). Hypothesis must measure both task success AND inference cost to claim practical value.

## Related Entities

- **exp0004**: Graph representations and GNNs in the agentic core (concept, parent)
- **exp0013**: Graph tokenization for structured reasoning (sibling, inside-the-model route)
- **exp0014**: Graph-conditioned diffusion for language (sibling, inside-the-model route)
- **exp0016**: Graph-structured memory retrieval (sibling, around-the-model route)
