---
title: Graph-structured memory with chunking improves long-context reasoning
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

A memory system that organizes long-context information into a navigable graph structure (inspired by the repo's Titans memory work) can support longer effective reasoning horizons than dense vector retrieval alone. By chunking context into connected nodes and using graph structure for navigation, agents can maintain coherence over 10K+ token contexts with more reliable reasoning than baseline retrieval-augmented generation.

## Hypothesis

Dense vector retrieval (embedding-based RAG) loses structural signal—which facts are related, in what order events occurred, what constraints connect entities. A graph-structured memory system where chunks are nodes and edges represent relationships/sequence/causality should enable:
- **Better context coherence**: traversing related chunks instead of independent retrieval
- **Longer effective reasoning**: 10K–100K tokens navigable with bounded working memory
- **More reliable answers**: fewer irrelevant chunk retrievals, more trace-like reasoning

A graph-memory agent should achieve ≥10% absolute improvement in QA/reasoning accuracy on long-context benchmarks vs. dense vector retrieval at comparable memory footprint.

## Independent Variable

**Memory structure:** Does organizing memory into explicit graph structure (chunks + relationship edges) improve reasoning accuracy vs. flat dense vector indexing of the same chunks?

The variable being tested is: does graph navigation provide better long-context coherence than similarity-based retrieval?

## Held Constant

- Total memory capacity: same number of chunks in both versions
- Chunk size: fixed window (e.g., 256 tokens)
- Hardware: 12-24GB VRAM
- Evaluation domain: long-document QA, multi-hop reasoning tasks
- Context length tested: 10K–100K tokens

## Target Outcomes

1. **Primary Outcome**: A working graph-structured memory system integrated into an agentic core. Demonstrated improvement on ≥1 long-context reasoning benchmark (e.g., HotpotQA, LongBench, or custom long-document QA) with ≥10% absolute accuracy improvement vs. dense vector baseline.

2. **Secondary Outcome**: Analysis of memory access patterns, showing whether graph-based navigation actually reduces redundant retrievals and improves efficiency.

## Acceptance Criteria

- **AC-1 — Graph memory system is implemented**: Code at `src/agents/graph_memory.py` (or similar, potentially reusing Titans infrastructure) implements chunk-node graph storage, edge creation (via learned or heuristic similarity), and graph-aware retrieval. System can store and retrieve chunks from a 100K-token document.
  - Falsifiable by: loading a long document, storing chunks, and running graph queries.

- **AC-2 — Baseline (dense retrieval) and treatment (graph memory) are evaluated on same benchmark**: Both systems indexed on ≥3 long documents (5K–50K tokens each) with ≥100 test QA instances. Results logged to MLflow.
  - Falsifiable by: checking MLflow and confirming both systems have results on same test set.

- **AC-3 — Graph memory achieves ≥10% accuracy improvement**: On held-out QA instances over long contexts, the graph-memory system achieves ≥10% absolute F1 or EM improvement vs. dense baseline, with equivalent or better inference speed.
  - Falsifiable by: computing QA metrics on test set for both systems.

## Risk and Validity Notes

- **Graph construction risk**: If edges are built poorly (e.g., no meaningful relationships), graph structure provides no signal. Edge construction (learned or heuristic) must be good enough to be useful.

- **Overhead**: Graph traversal might be slower than flat vector search. Hypothesis must measure wall-clock time and confirm that speedup or at least no unacceptable slowdown occurs.

- **Fairness of chunking**: Both systems use the same chunks. If the chunk boundaries are poorly chosen, both might fail. Hypothesis should use well-tuned chunk boundaries.

- **Affinity to Titans**: This hypothesis has high affinity with the repo's Titans memory work. Success would validate that Titans-style structured memory is useful beyond the original training context. Failure might indicate that structure is only valuable for specific task types (e.g., algorithmic reasoning) but not long-context retrieval.

## Related Entities

- **exp0004**: Graph representations and GNNs in the agentic core (concept, parent)
- **exp0013**: Graph tokenization for structured reasoning (sibling, inside-the-model route)
- **exp0014**: Graph-conditioned diffusion for language (sibling, inside-the-model route)
- **exp0015**: Dependency DAGs for planning (sibling, around-the-model route)
- Titans memory system in `/scripts/titans_memory.py` — sibling implementation for structured memory
