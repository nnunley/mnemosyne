---
title: Graph tokenization enables structured reasoning in small LLMs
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

**Route:** Inside-the-model (graph × LLM integration)

A small LLM (7-13B parameters) augmented with a learned graph tokenization scheme (converting structured graph inputs into special tokens) can solve reasoning tasks requiring explicit structural understanding at lower inference cost and with more reliable outputs than end-to-end dense transformers of the same scale.

## Hypothesis

Graph structures in reasoning problems carry signal that dense transformers struggle to extract at small scale. By learning a compact tokenization of graphs (nodes/edges → special tokens with positional/structural encoding), we can inject explicit graph awareness into a 7-13B LLM without architectural changes. This should improve:
- Correctness on algorithmic reasoning tasks (sorting, pathfinding, graph traversal)
- Generalization to unseen graph sizes/topologies
- Inference speed vs. pure-attention approaches

Compared to a baseline 7-13B LLM on the same task, graph-tokenized reasoning should achieve ≥10% absolute improvement in accuracy on held-out graph reasoning benchmarks.

## Independent Variable

**Graph tokenization design:** Does the specific tokenization scheme (nodes/edges represented as learned token embeddings with structural position encoding) enable better reasoning than baseline token-level graph encoding?

The variable being tested is: does a structured token vocabulary improve reasoning performance over naive "edges-as-sequences" representation?

## Held Constant

- Model size: 7-13B parameters (same backbone as baseline)
- Hardware constraints: 12-24GB VRAM
- Task domain: algorithmic reasoning on explicit graph structures (not knowledge graph IR)
- Evaluation metric: accuracy on test splits of graph-reasoning benchmarks

## Target Outcomes

1. **Primary Outcome**: A working graph-tokenization layer integrated into a 7-13B LLM (e.g., Mistral-7B or similar), trained and evaluated on a curated set of graph reasoning tasks with a ≥10% accuracy improvement vs. baseline.

2. **Secondary Outcome**: Inference time and token-count profiles showing whether graph tokenization reduces total tokens-to-answer or speeds convergence.

## Acceptance Criteria

- **AC-1 — Graph tokenizer is implemented and integrated**: Code exists at `src/models/graph_tokenizer.py` with a working integration into a 7-13B LLM base model. Tokenizer can encode arbitrary graphs as special tokens and decode outputs back to graphs.
  - Falsifiable by: attempting to run the tokenizer on sample graphs and confirming tokens are generated.

- **AC-2 — Baseline and treatment models are trained**: Both a baseline (no graph tokenization) and treatment (with tokenization) version of the same 7-13B model are trained on a shared graph-reasoning dataset for ≥1 epoch, saved checkpoints exist, loss curves are logged to MLflow.
  - Falsifiable by: checking `mlflow` runs and confirming both baseline and treatment checkpoints exist.

- **AC-3 — Accuracy improvement is ≥10% on test split**: Evaluated on a held-out test set (≥500 examples) of graph reasoning tasks, the treatment model achieves ≥10% absolute accuracy improvement over baseline, measured by exact-match accuracy on graph outputs.
  - Falsifiable by: running inference on test set and computing accuracy metrics.

## Risk and Validity Notes

- **Tokenization design risk**: A poor tokenization scheme (e.g., naive position encoding) might not help at all. The success of this hypothesis depends on good inductive bias in the token design.

- **Task selection risk**: If the chosen reasoning tasks don't actually require explicit graph structure (e.g., they're solvable by pattern-matching), the hypothesis may fail trivially. Tasks should be selected to require graph traversal or structural reasoning.

- **Baseline strength**: The baseline (7-13B without tokenization) must be given a fair chance; it should be trained on the same graph data with equal hyperparameter tuning. Otherwise, failure could be attributed to weak baseline training rather than tokenization benefit.

- **Generalization**: This hypothesis tests accuracy on known-size graphs. It does not test whether learned tokenization generalizes to very-large graphs (e.g., 1000+ nodes) or radically different graph types (e.g., from images vs. abstract graphs).

## Related Entities

- **exp0004**: Graph representations and GNNs in the agentic core (concept, parent)
- **exp0014**: Graph-conditioned diffusion for language (sibling, inside-the-model route)
- **exp0015**: Dependency DAGs for planning (sibling, around-the-model route)
- **exp0016**: Graph-structured memory retrieval (sibling, around-the-model route)
