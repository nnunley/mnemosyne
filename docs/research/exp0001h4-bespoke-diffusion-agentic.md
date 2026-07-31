---
title: Bespoke diffusion-based agentic LLM with parallel token denoising
status: hypothesis
kind: hypothesis
source: exp0001 ideate
started: 2026-07-31
completed:
verdict:
score: 0.65
worktree:
---

**Concept:** exp0001 — A trustworthy, fast core agentic LLM on local hardware

A custom diffusion-based LM (e.g., SEDD with agentic task tuning, or a discrete-diffusion approach) could theoretically generate agentic reasoning chains in fewer wall-clock steps than autoregressive decoding by denoising token distributions in parallel. This hypothesis tests whether parallel token generation + agentic data tuning achieves measured latency and reliability improvements sufficient to justify the engineering lift over fine-tuning an existing model (exp0001h2/h3).

## Hypothesis

A bespoke diffusion-based LM, trained on agentic trajectories with task-specific denoising schedules, will generate correct multi-step agentic plans with latency ≤150ms per plan (end-to-end) and ≥90% tool-call correctness, outperforming a fine-tuned 13B LLM by at least 20% in wall-clock task latency while maintaining ≥85% tool-calling accuracy. The parallel denoising architecture enables this speed advantage over serial autoregressive decoding.

## Independent Variable

The **model architecture**: switching from a standard Transformer LLM to a diffusion-based discrete-token denoiser (e.g., SEDD-style score-entropy loss with parallel token refinement). All training data, task distribution, and hardware are held constant to isolate the architectural effect.

## Held Constant

- **Training data**: Identical agentic trajectories as exp0001h2
- **Hardware**: RTX 4070 Ti 12GB + RTX 3090 24GB (same constraints)
- **Quantization method**: If needed, GPTQ or AWQ (but diffusion may not quantize as readily as dense LLMs)
- **Evaluation set**: Same held-out agentic trajectories used for 13B/7B evaluation
- **Baseline**: The fine-tuned 13B model (exp0001h2) as the reference for latency/accuracy trade-off
- **Task**: Identical agentic evaluation protocol (tool-use, multi-step reasoning)

## Target Outcomes

1. **Latency Target**: End-to-end latency for a representative agentic plan (e.g., "generate a 5-step action sequence") is ≤150ms on RTX 3090, compared to ~300–500ms for the 13B fine-tuned baseline (2–3× speedup).

2. **Accuracy Target**: Tool-calling accuracy ≥85% (same bar as 13B, even with architectural change).

3. **Reliability Target**: ≥95% syntactically valid tool calls (same as fine-tune routes).

4. **Memory Efficiency**: Model fits in ≤10GB on RTX 3090 or ≤12GB on RTX 4070 Ti (smaller footprint than 13B quantized).

5. **Training Efficiency**: Fine-tuning on agentic data converges in <10 days on RTX 3090 (acceptable overhead for parallel-generation architecture).

## Acceptance Criteria

- **AC-1 — Architecture is implemented**: A complete diffusion-based LM implementation (encoder/decoder, noise schedule, diffusion loss for discrete tokens, sampling procedure) runs end-to-end on one of the target GPUs.
  - Falsifiable by: committing working model code and a training script that trains successfully on agentic data.

- **AC-2 — Latency target is met**: Measured end-to-end latency for agentic plan generation (5–10 step action sequences) is ≤150ms per plan on RTX 3090.
  - Falsifiable by: running inference on 100+ agentic prompts and recording wall-clock time; mean must be ≤150ms.

- **AC-3 — Latency outperforms fine-tuned 13B**: The diffusion model is ≥2× faster than fine-tuned 13B (i.e., 13B at ~300ms → diffusion at ≤150ms).
  - Falsifiable by: side-by-side latency comparison on identical prompts.

- **AC-4 — Accuracy is preserved**: Tool-calling accuracy on the same evaluation set is ≥85%, not degraded from 13B due to architectural change.
  - Falsifiable by: evaluation script on held-out agentic trajectories.

- **AC-5 — Reliability meets bar**: ≥95% syntactically valid tool calls.
  - Falsifiable by: parse-error rate on evaluation set.

- **AC-6 — Outperforms baseline without fine-tuning**: The diffusion model, even without agentic fine-tuning, achieves latency and accuracy improvements over a fine-tuned 13B baseline on tool-use tasks (suggesting the architecture itself is the driver, not just the data tuning).
  - Falsifiable by: evaluating diffusion model with and without agentic fine-tuning; effect size attributable to architecture should be measurable.

- **AC-7 — Memory footprint is smaller**: Model and weights fit in ≤10GB active VRAM during inference (compare to ≤8GB for quantized 13B).
  - Falsifiable by: memory-profiling inference and recording peak VRAM.

- **AC-8 — Engineering cost is justified**: The implementation time and debug effort are documented. If >3 person-weeks of engineering are required, the hypothesis is flagged as "high-cost, verify speedup is real" even if AC-1 through AC-7 pass.
  - Falsifiable by: tracking commits and noting implementation complexity.

## Risk and Validity Notes

- **Architectural immaturity**: Discrete diffusion for LLMs is less mature than continuous diffusion for images; prior work (SEDD, other discrete approaches) shows mixed results. This hypothesis bets on field progress but is inherently riskier than fine-tuning.

- **Quantization incompatibility**: Diffusion models often train and sample with continuous latents and discrete outputs; quantization may break the denoising dynamics. This hypothesis assumes the diffusion model can run without aggressive quantization, trading VRAM efficiency for correctness.

- **Convergence difficulty**: Discrete diffusion training can be finicky (noise schedule tuning, loss weighting); the hypothesis assumes convergence can be achieved within the 10-day training budget. If training is unstable, ACs 1 and 2 both fail.

- **Confound with task-specific adaptation**: The speedup might come from task-specific prompt engineering or sampling strategy, not the architecture itself. AC-6 attempts to isolate this (comparing fine-tuned diffusion vs. non-fine-tuned), but the distinction is subtle.

- **Inference-time cost**: Parallel denoising requires multiple forward passes (e.g., N denoising steps); if each step is slow, the total latency may not improve despite parallelization. AC-2 measures end-to-end latency, which should catch this.

- **Tool-call grounding remains hard**: Even with parallel generation, ensuring the model converges to correct tool calls requires careful loss design. The hypothesis tests whether this is achievable but provides no guarantee.

## Pilot Plan (Sketched)

1. **Setup** (2 days): Implement a minimal discrete-diffusion LM using existing libraries (e.g., HuggingFace Diffusers, or a from-scratch implementation).

2. **Baseline run** (1 day): Train the diffusion model on a small subset (1K examples) of agentic data; verify training converges and sampling produces coherent text.

3. **Latency measurement** (1 day): Profile inference latency for agentic prompts; if already >150ms, proceed cautiously and flag for redesign.

4. **Accuracy check** (1 day): Evaluate accuracy on held-out agentic trajectories; score tool-call correctness.

5. **Compare to 13B** (1 day): Run the fine-tuned 13B model (from exp0001h2) on identical prompts; compare latency and accuracy.

6. **Decision** (1 day): If AC-1 through AC-7 are met, recommend full training run on 50K+ agentic examples. If latency >150ms or accuracy <85%, flag the route as not viable or needing architectural redesign before full investment.

## Related Entities

- **exp0001**: A trustworthy, fast core agentic LLM on local hardware (concept)
- **exp0001h1**: Data-scarcity premise re-audit (provides training data sources)
- **exp0001h2**: Fine-tune 13B model (baseline for latency/accuracy comparison)
- **exp0001h3**: Fine-tune 7B model (lighter-weight fine-tune alternative)
- **exp0002**: Recursive-depth diffusion LM (related diffusion architecture, may share code/learnings)
