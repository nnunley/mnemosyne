---
title: Fine-tune a quantized 13B LLM on agentic trajectories
status: hypothesis
kind: hypothesis
source: exp0001 ideate
started: 2026-07-31
completed:
verdict:
score: 0.85
worktree:
---

**Concept:** exp0001 — A trustworthy, fast core agentic LLM on local hardware

A mid-scale open LLM (Llama 2 13B, Mistral 13B, or similar) quantized to 6–8GB, fine-tuned on agentic trajectories, is expected to outperform a bespoke diffusion architecture on the mission's end-value metrics (latency, tok/s, tool-calling accuracy) while requiring significantly less custom engineering than a diffusion-based route.

## Hypothesis

Fine-tuning a quantized 13B open LLM on agentic data (tool-use, planning, multi-step reasoning trajectories) will produce a model capable of:
1. Generating correct tool calls and execution plans in <100ms per token on RTX 3090 (latency anchor)
2. Completing a representative multi-step agentic task (fetch web data → parse → decide next action) in <5 seconds end-to-end, including model inference + tool dispatch
3. Achieving ≥85% tool-call correctness on a held-out test set of agent trajectories
4. Running on local hardware (RTX 4070 Ti 12GB + RTX 3090 24GB) without external serving infrastructure

The fine-tuned model is expected to meet these targets faster and more reliably than a bespoke diffusion-based route (exp0001h4) because it leverages pre-trained knowledge and only requires tuning on the agentic task distribution, reducing both implementation and training cost.

## Independent Variable

The **fine-tuning task and data composition**: a 13B base model is instruction-tuned specifically on agentic trajectories, with the training data optimized for tool-use examples and multi-step planning. This is the change being tested; everything else is held constant.

## Held Constant

- **Base model architecture**: Transformer decoder, standard LLM head (no diffusion, no recursion, no architectural changes)
- **Hardware**: RTX 4070 Ti 12GB + RTX 3090 24GB (same as exp0001 constraint)
- **Quantization method**: GPTQ or AWQ to 4-bit (standard, reproducible)
- **Training infrastructure**: HuggingFace transformers + standard fine-tuning loop (no distributed training required for 13B with LoRA)
- **Baseline**: The quantized 13B model without fine-tuning on agentic data (zero-shot tool-calling)
- **Evaluation hardware**: Inference runs on the same RTX 3090 for latency measurement

## Target Outcomes

1. **Latency Target**: ≥10 tok/s generation speed on RTX 3090 (agentic workloads often require short reasoning chains; maintaining >10 tok/s is critical for user-facing multi-step tasks)

2. **Task Latency Target**: A representative "fetch + parse + decide" agentic task (e.g., "search the web for X, extract Y, decide whether to call tool Z") completes in <5 seconds end-to-end, including model inference + tool-call overhead

3. **Tool-Calling Accuracy**: ≥85% correctness on a held-out set of 100+ multi-step agent trajectories (tool-call parameters must be correctly extracted and formatted)

4. **Reliability Metric**: The model produces valid, parseable tool calls (syntax correctness) in ≥95% of attempted tool-use scenarios

## Acceptance Criteria

- **AC-1 — Fine-tuning runs and completes**: A supervised fine-tuning run on merged agentic data (≥50K examples from exp0001h1's audit) completes on RTX 3090 with quantization, reaching ≤6% convergence (VRAM usage <20GB, training time <7 days)
  - Falsifiable by: committing the fine-tuning script and run logs showing successful convergence and peak memory usage.

- **AC-2 — Latency requirement is met**: Inference on the fine-tuned model achieves ≥10 tok/s on RTX 3090 for agentic token sequences (non-cherry-picked; measured over 1K+ generated tokens across multiple prompts).
  - Falsifiable by: running the model on a benchmark agentic prompt set and recording `tokens_generated / inference_time_seconds`.

- **AC-3 — Task-level latency is met**: An end-to-end agentic task (defined in the propose stage, with mocked tools to eliminate tool-execution variance) completes in <5 seconds, including model inference latency.
  - Falsifiable by: running the task 10+ times and recording wall-clock time; the median must be <5s.

- **AC-4 — Tool-calling accuracy ≥85%**: Evaluation on a held-out agentic trajectory set (≥100 examples) shows the model extracting tool-call parameters correctly in ≥85% of cases, with a clear definition of "correctness" (parameter types, value ranges).
  - Falsifiable by: manually or programmatically grading model outputs against ground-truth tool calls.

- **AC-5 — Reliability ≥95%**: The model produces syntactically valid tool-call JSON/markup in ≥95% of tool-use scenarios (no crashed parses, malformed calls, or timeouts during tool-call dispatch).
  - Falsifiable by: running the model on agentic prompts and measuring parse-error rate.

- **AC-6 — Outperforms zero-shot baseline**: The fine-tuned model's latency, accuracy, and reliability all exceed the quantized base model's zero-shot performance on the same evaluation set by at least 10 percentage points (e.g., 50% → 60%+ accuracy, or 5 tok/s → 6.5+ tok/s).
  - Falsifiable by: running the same evaluation on the base model and comparing metrics side-by-side.

## Risk and Validity Notes

- **Data quality dependency**: The hypothesis assumes agentic training data (sourced in exp0001h1) is of sufficient quality to transfer to real tool-use scenarios. Poor-quality or narrow data could invalidate the result without proving the approach unworkable (distinguishes "method failed" from "data inadequate").

- **Quantization overhead**: Aggressive quantization (4-bit) may reduce latency gains; this hypothesis should verify quantization is worth the memory savings or propose alternatives (e.g., 8-bit, or selective quantization).

- **Tool-call grounding**: This hypothesis measures tool-call *generation* accuracy, not whether the model learns to *choose* the right tools. A later full-system test (exp0001h2-extended) would measure end-to-end task success, including tool-selection correctness.

- **Confound: Model scale**: A 13B model is larger than many bespoke architectures; part of the latency improvement might be due to the larger model capacity, not the fine-tuning method itself. Controls (comparison to 7B baseline) are needed to isolate the effect.

- **Single hardware target**: Latency is measured only on RTX 3090; if the model runs on RTX 4070 Ti (different memory bandwidth, smaller VRAM), latency may differ. Both GPUs should be tested if differences matter.

## Pilot Plan (Sketched)

1. **Setup** (1 day): Download quantized 13B model and merged agentic training data; set up fine-tuning environment with HuggingFace + LoRA.

2. **Fine-tune pilot** (2–3 days): Run full fine-tuning pass on LoRA adapters (~100 examples initially, then scale to 5K examples). Monitor convergence and VRAM.

3. **Baseline eval** (0.5 days): Evaluate quantized base model (zero-shot) on agentic prompt set, recording latency and accuracy.

4. **Fine-tuned eval** (1 day): Evaluate fine-tuned model on same set; compare to baseline.

5. **Decision** (0.5 days): If AC-1 through AC-6 are met, recommend full training on 50K+ examples. If any AC fails, flag the failure for rootcauseanalysis (data quality, model choice, quantization, or method unsuitability) and propose revisions.

## Related Entities

- **exp0001**: A trustworthy, fast core agentic LLM on local hardware (concept)
- **exp0001h1**: Data-scarcity premise re-audit (prior hypothesis; provides dataset sources)
- **exp0001h4**: Bespoke diffusion agentic core (competing hypothesis)
- **exp0001h3**: Fine-tune 7B model (sibling hypothesis; lighter-weight alternative)
