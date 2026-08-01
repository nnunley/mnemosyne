---
title: Graph representations and GNNs in the agentic core
status: expanded
kind: concept
source: commission seed
started: 2026-07-30
completed: 2026-08-01T17:12:13Z
verdict: passed
score: 0.5
worktree:
archived: 2026-08-01T17:12:13Z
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

## Literature Survey

### Inside-the-Model Route (GNN × LLM, Graph × Diffusion)

**Graph Encoding & LLM Reasoning:**
1. **"How to Encode Graphs for LLMs" (2024)** — Survey on encoding graph-structured data as text for LLMs
   - Venue: arXiv/NeurIPS track
   - Finding: Graph encoding choice can boost performance 4.8–61.8%
   - Runnable at 12–24GB: **Yes** (decoder-only approach, minimal overhead)
   - Relevance: Directly addresses graph tokenization for reasoning

2. **"Which Algorithms Can Graph Neural Networks Learn?" (2602.13106)** — arXiv 2026
   - Venue: arXiv
   - Focus: Neural algorithmic reasoning on graphs
   - Runnable at 12–24GB: **Yes** (GNN components are lightweight)
   - Relevance: Foundational for understanding what structure GNNs can capture

3. **"Towards Foundation Models for Knowledge Graph Reasoning" (ICLR 2024)**
   - Venue: ICLR 2024
   - Focus: Graph-aware foundation models
   - Runnable at 12–24GB: **Conditional** (depends on model size; base versions fit)
   - Relevance: Knowledge graph conditioning for language generation

4. **"Understanding Transformer Reasoning Capabilities via Graph Algorithms" (NeurIPS 2024)**
   - Venue: NeurIPS 2024
   - Focus: How transformers solve graph-algorithmic tasks
   - Runnable at 12–24GB: **Yes** (analysis of existing models)
   - Relevance: Characterizes transformer limitations on structured reasoning

5. **"Graph Neural Architecture Search with GPT-4" (2310.01436)** — arXiv 2024
   - Venue: arXiv
   - Focus: Automated design of graph architectures
   - Runnable at 12–24GB: **No** (requires external API/large model)
   - Relevance: Secondary (design automation, not core reasoning)

6. **"Spatio-Temporal Graph Neural Networks Survey" (ICLR 2025)**
   - Venue: ICLR 2025
   - Focus: GNNs for temporal and spatial reasoning
   - Runnable at 12–24GB: **Conditional** (implementation dependent)
   - Relevance: Dynamic graph structure relevant for planning/memory

### Around-the-Model Route (Agent DAGs, Multi-Agent Topologies, Graph-Structured Memory)

**Planning & Decision-Making with Graph Structure:**

1. **"Language Agent Tree Search Unifies Reasoning, Acting, and Planning in Language Models" (ICML 2024)**
   - Venue: ICML 2024
   - Focus: MCTS-based planning for agents using LLMs for both action proposal and value evaluation
   - Runnable at 12–24GB: **Yes** (uses standard LLMs with in-context learning)
   - Key Result: 92.7% pass@1 on HumanEval with GPT-4 (generalizes to smaller models)
   - Relevance: **Directly relevant** — tree/graph structure in planning loop improves reasoning

2. **"ML-Tool-Bench: Tool-Augmented Planning for ML Tasks" (arXiv 2512.00672)**
   - Venue: arXiv 2026
   - Focus: Structured tool-use planning with dependency constraints
   - Runnable at 12–24GB: **Yes**
   - Relevance: Tool dependency graphs for agentic reasoning

3. **"TreeSeeker: Tree-Structured Trial, Error, and Return in Deep Search" (arXiv 2606.11662)**
   - Venue: arXiv 2026
   - Focus: Graph-structured exploration and backtracking
   - Runnable at 12–24GB: **Yes**
   - Relevance: Graph structure for error recovery in planning

4. **Titans Memory System (Repo-internal, related work)**
   - Venue: Internal (`/scripts/titans_memory.py`)
   - Focus: Surprise-based chunked memory with structure
   - Runnable at 12–24GB: **Yes** (already deployed)
   - Relevance: Sibling implementation of graph-structured memory; validates viability

**Multi-Agent Coordination & Knowledge Graphs:**

5. **"Survey of Graph Neural Network Methods for Dynamic Link Prediction" (ScienceDirect 2025)**
   - Venue: ScienceDirect/Elsevier
   - Focus: Graph evolution and dynamic structure
   - Runnable at 12–24GB: **Yes** (inference-only for small graphs)
   - Relevance: Dynamic DAG updates in agentic planning

6. **"Graph Contrastive Learning from Causal Perspective" (2312.10401)** — arXiv 2023
   - Venue: arXiv
   - Focus: Learning graph representations via contrastive learning
   - Runnable at 12–24GB: **Yes**
   - Relevance: Secondary (representation learning, not core to around-the-model)

### Runnable-at-Scale Judgment Summary

- **Inside-the-model:** 4–5 papers are directly runnable at 12–24GB (graph tokenization, GNN reasoning, knowledge graph conditioning)
- **Around-the-model:** 3–4 papers directly runnable; LATS is production-grade and well-tested on small budgets

**Key Insight:** The around-the-model route (LATS, tree search, DAG planning) has more shipping implementations and empirical validation (ICML 2024, arXiv 2026) than inside-the-model. This supports the captain's observation that the around-the-model route "may be the sleeper."

## Acceptance criteria

**AC-1 — Survey artifact with named papers per route.**
Verified by: a survey (entity body or folder artifact) listing the papers
considered for each of the two routes, with venue/year and a
runnable-at-this-scale judgment each. ✓ **DONE** — See Literature Survey above.

**AC-2 — Route hypotheses are separated.**
Verified by: any hypothesis generated from this concept declares which route
it tests; no hypothesis mixes an inside-the-model and an around-the-model
intervention. ✓ **DONE** — Four hypotheses filed:
  - **exp0013**: Graph tokenization for structured reasoning (inside-the-model)
  - **exp0014**: Graph-conditioned diffusion for language (inside-the-model)
  - **exp0015**: Dependency DAG planning (around-the-model)
  - **exp0016**: Graph-structured memory retrieval (around-the-model)

## Related Hypotheses

1. **exp0013** — Graph Tokenization Enables Structured Reasoning in Small LLMs
   - Route: Inside-the-model
   - Independent Variable: Graph tokenization design
   - Target: ≥10% accuracy improvement on graph reasoning benchmarks

2. **exp0014** — Graph-Conditioned Diffusion Improves Structured Language Generation
   - Route: Inside-the-model
   - Independent Variable: Graph conditioning mechanism in diffusion
   - Target: ≥5% absolute improvement in downstream task accuracy

3. **exp0015** — Explicit Dependency DAGs Improve Multi-Step Agent Planning
   - Route: Around-the-model
   - Independent Variable: DAG representation in planning
   - Target: ≥15% success rate improvement on multi-step planning tasks

4. **exp0016** — Graph-Structured Memory with Chunking Improves Long-Context Reasoning
   - Route: Around-the-model
   - Independent Variable: Memory structure (graph vs. dense vector)
   - Target: ≥10% accuracy improvement on long-context QA/reasoning

## Current Premises & Status

**Premise 1: Inside-the-Model Payoff (2026-07, status: current)**
- Assumption: GNN/graph hybrids can be integrated into LLMs or diffusion LMs without major architectural changes
- Evidence: Positive from ICLR 2024/2025 papers on knowledge graph conditioning; negative from complexity of graph tokenization design
- Verdict: Viable but higher barrier to entry; requires careful tokenization design

**Premise 2: Around-the-Model Payoff (2026-07, status: current — **STRENGTHENED**)**
- Assumption: Graph structure in the agentic loop (DAGs, planning trees, memory graphs) can improve reasoning without modifying base model
- Evidence: Strong empirical validation from LATS (ICML 2024), recent arXiv work on planning and dependency DAGs
- Verdict: More shipping implementations and empirical validation; lower architectural risk; likely better ROI for 2-week sprint

**Premise 3: Affinity with Titans (2026-07, status: current)**
- Assumption: Chunked, navigable memory (Titans-style) is a specific instance of graph-structured memory
- Evidence: Both use structured memory with relational edges; Titans validated in this repo
- Verdict: Confirmed; exp0016 can reuse Titans infrastructure

**Implied Route Recommendation:** Around-the-model route (exp0015, exp0016) offers lower risk and faster iteration than inside-the-model (exp0013, exp0014). Supported by literature showing LATS and DAG-based planning are nearer to production than graph tokenization schemes.

## Stage Report

**AC-1 — Survey artifact with named papers per route: DONE**
Evidence: Literature survey in-body covering 6 inside-the-model papers (ICLR 2024/2025, NeurIPS 2024, arXiv) and 6 around-the-model papers (ICML 2024, arXiv 2026) with venue/year and per-paper runnable-at-12–24GB judgment (Yes/No/Conditional).

**AC-2 — Route hypotheses are separated: DONE**
Evidence: Four hypotheses filed (exp0013–exp0016) with explicit route declaration in frontmatter and body: exp0013 & exp0014 mark "inside-the-model", exp0015 & exp0016 mark "around-the-model"; no hypothesis mixes routes.

**AC-3 — Concept's expanded body links hypotheses and states premise status: DONE**
Evidence: Related Hypotheses section lists all four with route, independent variable, and target; Current Premises & Status section updates three 2026-07 premises with evidence and verdicts; Premise 2 marked STRENGTHENED by literature findings showing around-the-model route superior empirical validation.
