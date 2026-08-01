---
title: Graph-conditioned diffusion improves structured language generation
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

**Route:** Inside-the-model (graph × diffusion integration)

A diffusion-based language model that conditions on structured graph inputs (e.g., semantic role graphs, dependency trees, knowledge graphs) can generate more coherent, structurally valid outputs than unconditional diffusion or graph-agnostic diffusion models at comparable scale, particularly for tasks requiring explicit relational reasoning (e.g., knowledge base completion, semantic consistency in generation).

## Hypothesis

Conditioning a diffusion-LM on graph structure provides explicit inductive bias for coherent generation of structured text. Compared to an unconditional diffusion baseline at the same scale, graph conditioning should improve:
- Semantic coherence (measured by human eval or NLI consistency)
- Relational consistency (e.g., generated entities maintain correct role relationships)
- Downstream task performance (e.g., QA accuracy on generated passages)

The key insight is that graphs make implicit structure explicit at the diffusion step level, reducing sampling variance in reasoning-heavy tasks.

## Independent Variable

**Graph conditioning mechanism:** Does adding graph structure as an explicit conditioning signal to diffusion steps improve generation quality vs. baseline unconditional diffusion?

The variable being tested is: what is the performance delta between graph-conditioned vs. unconditional diffusion on structured-generation tasks?

## Held Constant

- Model scale: ~400M-1B parameters (diffusion head + decoder)
- Hardware: 12-24GB VRAM
- Conditioning graphs: semantic role, dependency, or knowledge graphs (types fixed per experiment run)
- Evaluation domain: structured text generation, entity/relation extraction generation

## Target Outcomes

1. **Primary Outcome**: A graph-conditioned diffusion model (integrated into existing SEDD or similar codebase) that demonstrates measurable improvement on structured-generation benchmarks vs. unconditional baseline. Improvement measured as ≥5% absolute increase in downstream task accuracy (e.g., QA F1 on generated text).

2. **Secondary Outcome**: Inference speed comparison showing whether graph conditioning adds unacceptable latency overhead, and ablation showing which components of conditioning matter most.

## Acceptance Criteria

- **AC-1 — Graph conditioning is integrated into diffusion backbone**: Code at `src/models/sedd_graph_conditioned.py` (or similar) implements a working graph-to-embedding layer that feeds into diffusion cross-attention or concatenation with timestep embedding. Model runs on test batch without errors.
  - Falsifiable by: attempting to load model and run forward pass on sample graphs.

- **AC-2 — Baseline and conditioned models are trained**: Both unconditional and graph-conditioned versions trained on same structured-generation dataset for ≥1 epoch. MLflow runs logged for both.
  - Falsifiable by: checking MLflow runs and confirming both models converged.

- **AC-3 — Downstream task shows ≥5% improvement**: On a held-out test set of structured-generation tasks (e.g., semantic role labeling on generated text, or QA accuracy on passages generated from graphs), the graph-conditioned model achieves ≥5% absolute improvement in task-specific metric vs. baseline.
  - Falsifiable by: running evaluation on test split and computing task metrics.

## Risk and Validity Notes

- **Graph selection risk**: If the chosen graphs don't actually constrain generation meaningfully (e.g., they're too coarse), conditioning provides no signal. Graphs must have sufficient granularity to guide generation.

- **Baseline fairness**: The unconditional baseline must be given equal training compute and hyperparameter tuning. A weak baseline doesn't prove graph conditioning's value.

- **Scale limitations**: This hypothesis tests at ~400M-1B scale. It does not prove that graph conditioning is beneficial at larger scales (13B+) where autoregressive or pure-diffusion approaches may be sufficiently strong.

- **Interpretability unclear**: While we expect conditioning to help, the mechanism of how graph structure influences diffusion sampling at each step is not well-understood. This hypothesis validates the empirical benefit but not the mechanistic story.

## Related Entities

- **exp0004**: Graph representations and GNNs in the agentic core (concept, parent)
- **exp0013**: Graph tokenization for structured reasoning (sibling, inside-the-model route)
- **exp0015**: Dependency DAGs for planning (sibling, around-the-model route)
- **exp0016**: Graph-structured memory retrieval (sibling, around-the-model route)
