---
title: Fine-tune a quantized 7B LLM on agentic trajectories
status: hypothesis
kind: hypothesis
source: exp0001 ideate
started: 2026-07-31
completed:
verdict:
score: 0.80
worktree:
---

**Concept:** exp0001 — A trustworthy, fast core agentic LLM on local hardware

A smaller open LLM (Mistral 7B, Qwen 7B, or similar) quantized to 3–4GB provides a faster iteration cycle and lower memory footprint than the 13B route (exp0001h2), at the risk of reduced model capacity. This hypothesis tests whether a lightweight fine-tuned 7B model can still meet the agentic core's latency and reliability targets, trading model capacity for engineering speed and training efficiency.

## Hypothesis

A fine-tuned quantized 7B LLM on agentic data will achieve latency and tool-calling accuracy comparable to or better than the 13B route (exp0001h2), with measurably faster training and inference per token, enabling faster iteration for the ideate-to-pilot cycle. The hypothesis predicts that the trade-off (smaller model capacity vs. faster training/inference) is worthwhile for establishing a proof-of-concept agentic core.

## Independent Variable

The **base model scale**: switching from 13B to 7B, with all fine-tuning task and data composition held identical to exp0001h2. This isolates the effect of model size on latency, training time, and accuracy.

## Held Constant

- **Fine-tuning task**: Identical agentic trajectory data as exp0001h2 (tool-use, planning, multi-step reasoning)
- **Quantization method**: GPTQ or AWQ to 4-bit (consistent with exp0001h2)
- **Hardware**: RTX 4070 Ti 12GB + RTX 3090 24GB
- **Training infrastructure**: HuggingFace transformers + LoRA fine-tuning (same setup as exp0001h2)
- **Evaluation metrics**: Same latency, accuracy, reliability criteria as exp0001h2
- **Baseline**: Quantized 7B model without agentic fine-tuning (zero-shot)

## Target Outcomes

1. **Inference Latency Target**: ≥12 tok/s on RTX 3090 (smaller model should be faster than 13B; target is higher to justify the model-size trade-off)

2. **Task Latency Target**: Same as exp0001h2: <5 seconds end-to-end for "fetch + parse + decide" agentic task

3. **Tool-Calling Accuracy**: ≥80% (accepting 5% reduction vs. 13B due to smaller capacity; still > baseline zero-shot)

4. **Training Efficiency**: Fine-tuning completes in <5 days on RTX 3090 (faster than 13B, which targets <7 days), with peak VRAM <18GB

5. **Reliability Metric**: ≥95% syntactically valid tool calls (same bar as exp0001h2)

## Acceptance Criteria

- **AC-1 — Fine-tuning runs and completes faster**: A supervised fine-tuning run on the same agentic data as exp0001h2 completes in <5 days on RTX 3090 with quantization, reaching convergence with VRAM usage <18GB.
  - Falsifiable by: committing fine-tuning logs and wall-clock training time.

- **AC-2 — Latency outperforms 13B**: Inference speed on RTX 3090 is ≥12 tok/s, and measured latency per token is ≤85% of the 13B model's latency (i.e., 7B is measurably faster).
  - Falsifiable by: running both models on identical agentic prompts and comparing throughput.

- **AC-3 — Task latency is met**: End-to-end agentic task completes in <5 seconds (same target as 13B route).
  - Falsifiable by: running the task 10+ times and recording median time.

- **AC-4 — Accuracy is acceptable**: Tool-calling accuracy is ≥80% on held-out evaluation set (5% reduction from 13B is acceptable given model-size trade-off).
  - Falsifiable by: evaluation script comparing ground-truth and model-generated tool calls.

- **AC-5 — Reliability meets bar**: ≥95% of tool-call attempts produce syntactically valid, parseable output.
  - Falsifiable by: parse-error rate over agentic evaluation set.

- **AC-6 — Outperforms zero-shot baseline**: The fine-tuned 7B model's accuracy and reliability exceed the zero-shot 7B model's performance by at least 10 percentage points.
  - Falsifiable by: baseline evaluation on the same 7B model without fine-tuning.

- **AC-7 — Decision rule for 7B vs. 13B**: If AC-1 through AC-6 are met, and if training time is <5 days AND latency is ≥12 tok/s, then 7B route is viable and may be preferred for rapid iteration. If latency drops below 8 tok/s OR accuracy below 75%, the 13B route is recommended instead.
  - Falsifiable by: comparing metrics; decision rule is deterministic.

## Risk and Validity Notes

- **Capacity limitation**: A 7B model may struggle with complex reasoning chains or novel tool combinations that a 13B model handles; this hypothesis tests a narrower distribution of agentic tasks. Full system integration (exp0001h3-extended) would reveal capacity limitations in deployment.

- **Data quality even more critical**: Smaller models are more sensitive to training data quality; poor data has a larger impact on 7B than 13B. This hypothesis assumes exp0001h1's data audit confirms sufficient quality.

- **Quantization bottleneck**: 4-bit quantization on a 7B model may hit diminishing returns; the model is already memory-constrained. The hypothesis should test whether 8-bit quantization (slightly larger but less aggressive) is needed.

- **Confound with training data subset**: If the 7B training run uses a smaller data subset than 13B (to fit memory), the comparison is unfair. This hypothesis requires identical data for both routes.

- **Single training regime**: Only LoRA-style fine-tuning is tested; other approaches (full fine-tune, prefix tuning, or mixture-of-experts routing) are not explored in this hypothesis.

## Pilot Plan (Sketched)

1. **Setup** (1 day): Download quantized 7B model; reuse fine-tuning environment and data from exp0001h2.

2. **Fine-tune pilot** (1–2 days): Run LoRA fine-tuning on initial data subset; monitor training time and VRAM.

3. **Baseline eval** (0.5 days): Evaluate zero-shot 7B on agentic prompts; record baseline latency and accuracy.

4. **Fine-tuned eval** (1 day): Evaluate fine-tuned 7B on same prompts; compare to baseline and 13B results (if available).

5. **Decision** (0.5 days): Assess AC-1 through AC-7. If 7B meets all ACs with <5-day training, recommend 7B for rapid iteration. Otherwise, recommend 13B (exp0001h2).

## Related Entities

- **exp0001**: A trustworthy, fast core agentic LLM on local hardware (concept)
- **exp0001h1**: Data-scarcity premise re-audit (provides dataset sources)
- **exp0001h2**: Fine-tune 13B model (sibling hypothesis; larger-capacity alternative)
- **exp0001h4**: Bespoke diffusion agentic core (competing approach)
