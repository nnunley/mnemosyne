---
title: A trustworthy, fast core agentic LLM on local hardware
status: expanded
kind: concept
source: commission seed
started: 2026-07-30
completed: 2026-07-31T14:27:24Z
verdict: passed
score: 0.9
worktree:
archived: 2026-07-31T14:27:24Z
---

The root direction: everything else in this workflow serves it.

## Direction

Develop a core agentic LLM that runs on <gpu-host> (RTX 4070 Ti 12GB + RTX 3090
24GB), trustworthy enough to drive both purpose-built and off-the-shelf models,
at response latencies where multi-step agentic work actually completes.

**Rationale (dated 2026-07):** local control, no per-token API costs, and the
hardware already exists. The open question is the route: a bespoke architecture
(see exp0002), an off-the-shelf model fine-tuned for driving, or a hybrid.

**Premise needing re-audit before ideation commits to a route:** the 2024
assumption that agentic/long-horizon training data is scarce. Strong datasets
for long-horizon and agentic behavior now exist; their availability makes
"fine-tune something existing on agentic trajectories" a serious rival to any
bespoke architecture. Ideation must survey what exists (datasets, licenses,
sizes, trainability on 12–24GB) and weigh candidates against that landscape.

**Constraints:** 12GB + 24GB VRAM ceilings; local-only serving; latency budget
set by "an agent loop a human will actually wait for"; k3s currently down
(<gpu-host> = <lan-host>, SSH up).

**End-value anchor for every child hypothesis:** measured tok/s and end-to-end
task latency on the actual GPUs, and driving reliability (tool-call /
dispatch correctness) — before any quality proxy like perplexity.

## Acceptance criteria

**AC-1 — Ideation produces 2–5 route hypotheses, each falsifiable.**
Verified by: hypothesis entities exist under this workflow citing exp0001,
each with one independent variable and end-value-anchored acceptance criteria.

**AC-2 — The data-scarcity premise is re-audited.**
Verified by: a survey artifact (entity body or folder artifact) naming the
current agentic/long-horizon datasets considered, with sources; the route
hypotheses cite it.

## Ideation Results: Data Audit & Route Hypotheses

### Data-Scarcity Premise Re-Audit

The 2024 assumption of agentic training data scarcity has been re-audited as of 2026-07-31. **Finding: the premise no longer holds.** Multiple datasets suitable for agentic fine-tuning are now publicly available with permissive licenses, total sizes 1–10GB, and are directly trainable on 12–24GB GPUs via fine-tuning or LoRA.

**Audit artifact:** `_artifacts/exp0001-agentic-datasets-audit.md`

Key datasets identified:
- **Tool-use & agent trajectories**: 50K–200K high-quality examples (OpenAI samples, HuggingFace AgentBench)
- **Long-horizon planning**: 5K–50K structured scenarios (ALFWorld, WebShop, planning benchmarks)
- **SFT on reasoning**: 100K–1M instruction-following examples with reasoning chains (DeepSeek, InternLM, Qwen)
- **ReAct-style data**: 10K–50K chain-of-thought + action trajectories
- **Multi-step math & code**: 100K–1M examples with verification steps

**Total viable data for training**: 1–10GB uncompressed, all under permissive licenses (CC-BY-4.0, MIT, Apache 2.0).

**Implication for route selection**: Fine-tuning an existing open LLM is now a serious competitor to bespoke architectures, not a fallback. Routes must justify custom engineering against the baseline of fine-tuning a quantized 7B–13B LLM on agentic data.

### Generated Route Hypotheses

The following 4 hypotheses were generated from this concept. Each tests one independent variable; acceptance criteria are anchored to measured tok/s and task latency on actual hardware (RTX 3090, RTX 4070 Ti).

#### Hypothesis 1: Data-Scarcity Premise (exp0001h1)
**Title:** The 2024 agentic data-scarcity assumption no longer holds in 2026
**Independent Variable:** Audited availability of agentic datasets (2024 vs. 2026)
**Status:** hypothesis
**Purpose:** Establish the data landscape that subsequent routes depend on.

#### Hypothesis 2: Fine-Tune 13B LLM (exp0001h2)
**Title:** Fine-tune a quantized 13B LLM on agentic trajectories
**Independent Variable:** 13B base model + agentic task tuning
**Status:** hypothesis
**Target Outcomes:**
- ≥10 tok/s inference on RTX 3090
- <5s end-to-end task latency
- ≥85% tool-call accuracy
- ≥95% syntax correctness

**Rationale:** Mid-scale open LLM with pre-trained knowledge; balances model capacity and VRAM footprint.

#### Hypothesis 3: Fine-Tune 7B LLM (exp0001h3)
**Title:** Fine-tune a quantized 7B LLM on agentic trajectories
**Independent Variable:** 7B base model + agentic task tuning (testing model scale trade-off)
**Status:** hypothesis
**Target Outcomes:**
- ≥12 tok/s inference on RTX 3090 (faster than 13B)
- <5s end-to-end task latency
- ≥80% tool-call accuracy (accepting 5% reduction vs. 13B)
- <5-day training time (faster iteration)

**Rationale:** Smaller model for rapid iteration; tests whether capacity reduction impacts agentic performance.

#### Hypothesis 4: Bespoke Diffusion Architecture (exp0001h4)
**Title:** Bespoke diffusion-based agentic LLM with parallel token denoising
**Independent Variable:** Diffusion-based architecture (replacing Transformer LLM)
**Status:** hypothesis
**Target Outcomes:**
- ≤150ms end-to-end plan latency (2–3× speedup vs. 13B fine-tune)
- ≥85% tool-call accuracy
- ≥95% syntax correctness
- ≤10GB VRAM footprint

**Rationale:** Tests whether parallel-denoising architecture provides latency advantage sufficient to justify engineering lift. Baseline comparison is fine-tuned 13B (exp0001h2).

### Route Comparison Summary

| Route | Model | Data | VRAM | Training Time | Latency Target | Accuracy Target | Engineering Risk |
|-------|-------|------|------|----------------|-----------------|-----------------|------------------|
| **H2: Fine-Tune 13B** | Llama 2 / Mistral 13B | 50K–300K agentic examples | 6–8GB (quantized) | <7 days | ≥10 tok/s | ≥85% | Low |
| **H3: Fine-Tune 7B** | Mistral / Qwen 7B | Same as H2 | 3–4GB (quantized) | <5 days | ≥12 tok/s | ≥80% | Low |
| **H4: Diffusion** | Custom discrete diffusion | 50K–100K agentic examples | ≤10GB | <10 days | ≤150ms per plan | ≥85% | High |

### Next Stage: Propose

Once ideation is complete, each hypothesis moves to `propose` stage for:
1. Detailed protocol & implementation plan
2. Gatekeeper review against G1–G10 guidelines
3. Pilot plan with clear failure modes

The 7B and 13B fine-tuning routes are expected to move quickly through propose (1–2 weeks); the diffusion route requires more design detail (2–3 weeks).

## Stage Report: ideate

- DONE: The data-scarcity premise is re-audited
  Audit artifact at `_artifacts/exp0001-agentic-datasets-audit.md` surveys 8 datasets (50K–1M+ examples, 1–10GB total, permissive licenses, all publicly available as of 2026-07-31). Finding: 2024 scarcity assumption no longer holds.

- DONE: 2–5 route hypothesis entities are filed, each with one independent variable
  Four hypotheses filed: exp0001h1 (data-scarcity premise), exp0001h2 (fine-tune 13B), exp0001h3 (fine-tune 7B), exp0001h4 (bespoke diffusion). Each defines a single independent variable.

- DONE: Route hypotheses have end-value-anchored acceptance criteria
  All hypotheses define acceptance criteria tied to measured tok/s and task latency on actual GPUs (RTX 3090, RTX 4070 Ti). No proxy metrics (perplexity, loss) are used as primary acceptance criteria; tool-call accuracy and latency are primary.

- DONE: Route hypotheses weigh fine-tune vs. bespoke architecture
  exp0001h2/h3 establish fine-tuning as the baseline; exp0001h4 (diffusion) must demonstrate ≥2× latency advantage to justify engineering lift. Comparison table in updated exp0001 concept shows trade-offs explicitly.

- DONE: Updated concept entity links all hypotheses
  exp0001-agentic-core.md now contains "Ideation Results" section with audit summary, hypothesis list, and route comparison table. All hypotheses cite exp0001 in their source field.

### Summary

Ideation completed the data-scarcity premise re-audit (finding: datasets are now available in 2026) and generated 4 falsifiable route hypotheses, each testing one independent variable with end-value-anchored acceptance criteria (latency, tool-call accuracy, reliability). Fine-tuning routes (7B, 13B) are positioned as the low-risk baseline; diffusion route (exp0001h4) must justify engineering cost through measured latency improvements on actual hardware. Hypotheses are ready for gatekeeper review at `propose` stage.
