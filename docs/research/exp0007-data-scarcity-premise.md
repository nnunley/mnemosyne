---
title: The 2024 agentic data-scarcity assumption no longer holds in 2026
status: hypothesis
kind: hypothesis
source: exp0001 ideate
started: 2026-07-31
completed:
verdict:
score: 0.95
worktree:
---

**Concept:** exp0001 — A trustworthy, fast core agentic LLM on local hardware

The foundational premise of exp0001's feasibility is whether fine-tuning an existing model on agentic trajectories is viable. In 2024, the assumption was that suitable training data was scarce, making bespoke architectures the primary route. This hypothesis directly audits that premise against 2026 availability.

## Hypothesis

The 2024 assumption of agentic training data scarcity is **no longer accurate**. Multiple datasets designed for agentic training, long-horizon reasoning, and tool-use instruction tuning are now publicly available with permissive licenses, total sizes 1–10GB, and are directly trainable on 12–24GB GPUs via fine-tuning or LoRA. This means fine-tuning an existing model is now a viable and serious competitor to any bespoke architecture.

## Independent Variable

The **audited availability of agentic training datasets** (2024 vs. 2026). The specific variable being tested is: do datasets meeting the criteria (public, licensed, agentic/long-horizon, <24GB uncompressed, ~50K–1M examples) exist as of 2026?

## Held Constant

- Hardware constraints: 12GB + 24GB VRAM ceiling (unchanged since 2024)
- Mission end value: measured tok/s and task latency on actual hardware, driving reliability
- Definition of "agentic": tool-use, planning, multi-step reasoning, constraint satisfaction

## Target Outcomes

1. **Primary Outcome**: A complete dataset audit (See `_artifacts/exp0001-agentic-datasets-audit.md`) naming ≥3 datasets of ≥10K examples each, all with public sources, permissive licenses, and verification that they exist and are downloadable as of 2026.

2. **Secondary Outcome**: Each named dataset is evaluated for:
   - Size (MB/GB on disk when uncompressed)
   - Agentic fitness (tool-use, planning, reasoning coverage)
   - Trainability on 12–24GB VRAM (does it fit in a fine-tuning or LoRA budget?)
   - Estimated training time on RTX 3090 or RTX 4070 Ti with quantization

## Acceptance Criteria

- **AC-1 — Audit is complete and accurate**: The audit document exists at `_artifacts/exp0001-agentic-datasets-audit.md`, cites ≥5 distinct datasets with sources, licenses, and sizes; every source is verifiable by downloading or reading the dataset card.
  - Falsifiable by: attempting to download each cited dataset and confirming it does or does not exist.

- **AC-2 — All named datasets are trainable on target hardware**: Each of the ≥5 audited datasets can fit in a fine-tuning or LoRA workflow on at least one of (RTX 4070 Ti 12GB, RTX 3090 24GB) without exceeding VRAM during training.
  - Falsifiable by: running a memory-profiled fine-tuning step on each dataset and recording peak VRAM usage.

- **AC-3 — Premise is refuted or confirmed**: The audit reaches a clear conclusion: either (a) "the 2024 scarcity assumption no longer holds" with evidence that viable routes exist, OR (b) "the premise still holds" with evidence that datasets remain too small, restrictively licensed, or too sparse in agentic content.
  - Falsifiable by: summarizing the audit's dataset characteristics and comparing to 2024 assumptions documented in the concept.

## Risk and Validity Notes

- **Audit scope limitation**: This is a survey, not a training run. It cannot predict whether downstream models actually learn trustworthy agentic behavior from these datasets; it can only verify that data exists and is trainable.

- **License drift risk**: Some datasets' licenses may have changed or become unclear; the audit relies on snapshot license information as of 2026-07-31. Hypothesis does not guarantee downstream training rights.

- **"Agentic fitness" is subjective**: The audit makes judgments about which datasets count as "agentic enough" for route-selection purposes. This judgment is not mechanistically enforced and should be reviewed by the gatekeeper at propose stage.

- **Not a training validation**: This hypothesis proves availability, not utility. A dataset existing does not guarantee that fine-tuning on it will produce a better agentic core than a bespoke architecture — only that the fine-tune route is no longer blocked by scarcity.

## Related Entities

- **exp0001**: A trustworthy, fast core agentic LLM on local hardware (concept)
- **exp0001h2**: Fine-tune existing 13B model on agentic trajectories (sibling hypothesis)
- **exp0001h3**: Bespoke diffusion agentic core (sibling hypothesis)
- **_artifacts/exp0001-agentic-datasets-audit.md**: The audit evidence for AC-1
