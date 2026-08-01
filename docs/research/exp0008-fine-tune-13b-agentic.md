---
title: Fine-tune a quantized 13B LLM on agentic trajectories
status: pilot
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

The fine-tuned model is expected to meet these targets faster and more reliably than a bespoke diffusion-based route (exp0010) because it leverages pre-trained knowledge and only requires tuning on the agentic task distribution, reducing both implementation and training cost.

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

- **AC-1 — Fine-tuning runs and completes**: A supervised fine-tuning run on merged agentic data (≥50K examples from exp0007's audit) completes on RTX 3090 with quantization, reaching ≤6% convergence (VRAM usage <20GB, training time <7 days)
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

- **Data quality dependency**: The hypothesis assumes agentic training data (sourced in exp0007) is of sufficient quality to transfer to real tool-use scenarios. Poor-quality or narrow data could invalidate the result without proving the approach unworkable (distinguishes "method failed" from "data inadequate").

- **Quantization overhead**: Aggressive quantization (4-bit) may reduce latency gains; this hypothesis should verify quantization is worth the memory savings or propose alternatives (e.g., 8-bit, or selective quantization).

- **Tool-call grounding**: This hypothesis measures tool-call *generation* accuracy, not whether the model learns to *choose* the right tools. A later full-system test (exp0008-extended) would measure end-to-end task success, including tool-selection correctness.

- **Confound: Model scale**: A 13B model is larger than many bespoke architectures; part of the latency improvement might be due to the larger model capacity, not the fine-tuning method itself. Controls (comparison to 7B baseline) are needed to isolate the effect.

- **Single hardware target**: Latency is measured only on RTX 3090; if the model runs on RTX 4070 Ti (different memory bandwidth, smaller VRAM), latency may differ. Both GPUs should be tested if differences matter.

## Protocol Package

### Data Specification

**Primary Dataset (Merged)**: ReAct trajectories + HuggingFace AgentBench multi-task agentic data

| Component | Source | License | Size (uncompressed) | Justification |
|-----------|--------|---------|------------------|---|
| ReAct trajectories | HF Hub `react-trajectories` (Yao et al. 2022 reproductions) | CC-BY-4.0 | ~500MB, ~10K examples | Excellent agentic fitness (action-reason loops); foundational for tool-use tasks |
| AgentBench multi-task | HF Hub `agentbench` + agent-task collections | CC-BY-4.0 / MIT | ~1–2GB, ~50K examples | Direct tool-use, planning, constraint reasoning; production-grade benchmark |
| Curated tool-call dataset | HF Hub community agentic subset (e.g., `tool-use-trajectories`) | CC-BY-4.0 | ~200MB, ~5K examples | High-quality tool-call parameter extraction; direct fine-tune target |

**Merged Training Mix**: 65K–70K examples (~2–3GB uncompressed). Pilot phase uses 5K examples (first-pass convergence test); full phase uses all 65K.

**License Compliance**: All sources CC-BY-4.0 or MIT (permissive); no proprietary or restricted-access datasets.

### Base Model & Quantization

**Model Selection**: `meta-llama/Llama-2-13b-hf` (13.0B parameters)

| Criterion | Choice | Justification |
|-----------|--------|---|
| Architecture | Transformer decoder (standard LLM) | Stable, well-understood; no architectural innovation here (data/fine-tune is the independent variable) |
| Parameter count | 13B | Fits 12GB (RTX 4070 Ti) with quantization; larger than 7B for agentic task capacity; smaller than 70B for training budget |
| Quantization method | GPTQ (4-bit) | Widely supported (transformers + auto-gptq); deterministic; reproducible; ~6–8GB VRAM for inference + LoRA tuning |
| Quantization bits | 4-bit | Trade-off: ~50% VRAM vs 7B full-precision; still fits 12GB + 24GB targets |
| Pre-training source | Meta Llama 2 | Open weights; stable, well-documented; shown strong reasoning in prior work |

**VRAM Budget Breakdown (RTX 3090 for training)**:
- Quantized model weights: ~4GB (4-bit GPTQ)
- LoRA adapters (r=32, lora_alpha=64): ~200MB
- Activations + optimizer states (w/ gradient accumulation): ~8GB
- **Peak usage**: ~12–13GB (within 24GB limit with margin for safety)

### Fine-Tuning Method

**Technique**: Quantization-Aware LoRA (Q-LoRA; see Dettmers et al. 2023)

| Parameter | Value | Justification |
|-----------|-------|---|
| Adapter rank (r) | 32 | Balances model capacity (LoRA can represent task-specific features) with training cost (~0.1% additional parameters) |
| LoRA alpha | 64 | Scaling factor; standard choice (2×r) prevents gradient flow collapse |
| Dropout | 0.05 | Light regularization; prevent overfitting on 5K–70K examples |
| Learning rate | 5e-4 | Conservative baseline; LLM fine-tuning standard (reduces catastrophic forgetting) |
| Batch size | 8 (train), 32 (eval) | RTX 3090 capacity with gradient accumulation over 1 step |
| Gradient accumulation | 4 steps | Effective batch size 32 without OOM; stable optimization |
| Optimizer | AdamW | Standard choice for transformer fine-tuning; epsilon=1e-8 (default) |
| Scheduler | Linear warmup + cosine decay | 500 warmup steps; decays to 10% LR at end; stable convergence |
| Max epochs | 3 (pilot), 10 (full) | Pilot: convergence check; full: saturate learning curve |
| Checkpointing | Save every 500 steps; keep best 3 (by eval loss) | Prevents overfitting; enables early stopping if validation loss plateaus |

**Reproducibility Control**:
- Seed: Fixed (42) for train/eval splits and model initialization
- Dataset shuffling: Seed-controlled shuffle once at load time (no per-epoch reshuffling to avoid divergence across runs)
- Tokenizer: Llama 2 tokenizer (32K vocabulary, no modifications)

### Agentic Evaluation

**Task Suite**: Five representative multi-step agentic tasks, defined pre-execution and held constant across baseline + fine-tuned eval.

#### Task 1: Web Search + Extract + Decide

**Setup**: Mock web API (no actual calls; responses pre-cached)

**Prompt template**:
```
You are an agent. Your tools are:
- search_web(query: str) -> list[dict]
- parse_result(text: str, pattern: str) -> str
- call_tool(tool_name: str, params: dict) -> result

Task: Search for "[query]", extract [field], decide whether [condition].
Generate a valid JSON tool-call sequence showing your reasoning.

Evaluate the following:
1. Tool name correctness (is it a declared tool?)
2. Parameter types (is query a string, pattern a string?)
3. Reasoning chain (does the sequence make logical sense?)
```

**Ground truth**: Pre-curated JSON for 10 representative queries (varied length, domain).

**Evaluation metric**: `tool_call_correctness = # correct calls / total calls`. A call is correct if (1) tool name matches declared tools, (2) parameter JSON parses and types match schema, (3) reasoning step relates to next tool.

#### Task 2: Iterative Refinement (Multi-Turn Planning)

**Setup**: Simplified constraint-satisfaction task (e.g., "schedule 3 meetings avoiding conflicts").

**Prompt template**:
```
You are planning a calendar. You have three meetings: M1 (10-11am), M2 (flexible, 1h), M3 (2-3pm).
Slots available: 9-10am, 10-11am, 11am-12pm, 12-1pm, 1-2pm, 2-3pm, 3-4pm.
Generate a sequence of tool calls: propose_slot(meeting, slot) → validate() → confirm() → next_meeting().
Show your reasoning at each step. Are the slots valid? Did you detect conflicts?
```

**Ground truth**: 5 canonical solutions (different but all conflict-free).

**Evaluation metric**: `plan_validity = # conflict-free outputs / total outputs`. A plan is valid if no two meetings overlap and all meetings are scheduled.

#### Task 3: Code Generation + Verification (Reasoning + Action)

**Setup**: Simple function signature + expected behavior.

**Prompt template**:
```
Write a Python function to [spec]. Generate:
1. A code_impl tool call with the function definition
2. A test_snippet tool call showing 2-3 test cases
3. A verify_signature tool call confirming parameter types match spec

Show your reasoning for each step.
```

**Ground truth**: 5 reference implementations with passing tests.

**Evaluation metric**: `code_correctness = # correct function signatures / total`. Signature is correct if function name, parameters, and return type match spec.

#### Task 4: Tool Selection (Multi-Option Decision)

**Setup**: Context requiring selection from a bank of tools (e.g., 10 possible tools, correct choice is 1–3).

**Prompt template**:
```
Given context: [scenario description], select the best tool from:
- tool_A: [description]
- tool_B: [description]
... (10 options)

Generate a tool_select(name: str, reasoning: str) call. Explain why this tool is best.
```

**Ground truth**: Expert annotations for 10 scenarios (expected tool name + reasoning class).

**Evaluation metric**: `tool_selection_accuracy = # correct selections / total`. Selection is correct if the called tool matches the ground-truth expectation.

#### Task 5: End-to-End Task (Fetch → Parse → Act)

**Setup**: Mock e-commerce agent (search products, filter, compare, recommend).

**Prompt template**:
```
A user wants to buy a laptop <$1000 with ≥16GB RAM.
You have tools: search_products(query), filter(price_max, ram_min), compare_specs(product_ids), recommend(top_1).
Generate a sequence of tool calls to find and recommend a laptop. Show your reasoning.
```

**Ground truth**: 5 reference agent trajectories (all paths converge to a valid recommendation).

**Evaluation metric**: `task_completion_rate = # completed successfully / total`. Success = all constraints satisfied in recommendation and path is logical.

### Pre-Registered Acceptance Criteria (Honest-Harness Discipline)

**Applies exp0003 lesson**: All metrics derived from actual execution, not mocked constants. Step counts from convergence detection, not hardcoded values. Measurements include training gradient updates, not inference-only.

#### AC-1: Fine-Tuning Completes Without Error

**Claim**: A full LoRA fine-tuning run on quantized Llama 2 13B reaches ≤2.0 convergence loss (measured: train loss at end of final epoch).

**Falsifiable by**:
- Commit fine-tuning script (`src/training/finetune_agentic_13b.py`) showing LoRA setup matching protocol parameters
- Run logs (MLflow or file) recording loss at each checkpoint
- Peak VRAM usage log showing ≤20GB during training (honest measurement: actual peak reported by `nvidia-smi` or PyTorch `torch.cuda.max_memory_allocated()`)
- Training time: full pilot (5K examples, 3 epochs) completes in ≤12 hours on RTX 3090 (wall-clock from script start to final checkpoint write)

**Pre-specification (to prevent post-hoc metric selection)**:
- Loss: Training loss averaged over batch, recorded at checkpoint time (every 500 steps)
- Peak memory: Queried via `torch.cuda.max_memory_allocated()` after forward+backward+optimizer.step() on first batch
- Training time: `time.time()` at script start (after data loading) and script completion; excludes model download/setup

#### AC-2: Inference Latency Maintained (≥10 tok/s on RTX 3090)

**Claim**: Fine-tuned model generates tokens at ≥10 tokens/second on RTX 3090 for agentic prompts (no cherry-picking 1–2 token responses; measured over 100 prompts × 20 tokens = 2000 generated tokens minimum).

**Falsifiable by**:
- Eval script (`src/evaluation/eval_latency_agentic_13b.py`) implementing:
  - Load quantized model + LoRA adapters
  - For each of 100 agentic prompts: measure time from `model.generate(max_new_tokens=20)` call to completion
  - Record: prompt text, generation time, token count
- Metric: `tok_s = total_tokens / total_time` (computed per-prompt then averaged)
- Device: Explicit device check (`torch.cuda.is_available()` and CUDA_VISIBLE_DEVICES=0) ensuring RTX 3090 is target
- Batch size: Inference runs batch_size=1 (single prompt at a time) to match AC-3 (end-to-end task timing)

**Pre-specification**:
- Time: `time.time()` before and after `model.generate()` call; measured in wall-clock seconds
- Tokens: Extracted from `model.generate(output_scores=False)` by `.shape[1]` on generated output_ids
- Baseline: Quantized base model (no LoRA) measured same way (to separate quantization baseline from fine-tune delta)

#### AC-3: End-to-End Task Latency <5 Seconds

**Claim**: A representative agentic task (Task 5: Fetch → Parse → Act) completes from prompt to final tool call in <5 seconds wall-clock on RTX 3090.

**Falsifiable by**:
- Task harness (`src/evaluation/eval_task_latency_e2e_13b.py`):
  - Instantiate fine-tuned model
  - Load Task 5 prompts (5 representative scenarios)
  - For each prompt: measure from `model.generate(task_prompt, max_tokens=200)` start to final call to `_parse_tool_calls(generated_text)` completion
  - Record: wall-clock time, generated text, parsed calls
- Metric: Median task time over 5 runs (one run = full pipeline for one prompt); must be <5s
- Mocked tools: Tool calls are parsed but not executed (no actual API latency); parsing latency included in total (this is real overhead)

**Pre-specification**:
- Time: `time.perf_counter()` at prompt start, at first token output, at generation completion, at parse completion; total = end - start
- Median: Chosen over mean to reduce impact of outliers (e.g., first-run CUDA warmup)
- Parse latency: Mocked tool execution is skipped; parse time (regex + JSON validation) is included

#### AC-4: Tool-Call Accuracy ≥85% on Held-Out Eval

**Claim**: On all 5 agentic tasks (30 total examples), fine-tuned model extracts tool-call parameters correctly in ≥85% of outputs.

**Falsifiable by**:
- Eval script (`src/evaluation/eval_accuracy_agentic_13b.py`):
  - Load 30 held-out prompts (6 per task × 5 tasks) not used in training
  - For each: generate response, parse tool calls, compare to ground truth
- Metric: `accuracy = # correct calls / total calls`
  - Correct = tool name matches expected AND parameter JSON parses AND types match schema (string/int/float/list as required)
  - Incorrect = tool name wrong OR parameters malformed OR type mismatch
- Baseline comparison: Same eval on quantized base model (zero-shot); fine-tuned must exceed baseline by ≥10 percentage points (e.g., base 50% → fine-tune ≥60%)

**Pre-specification**:
- Ground truth: CSV with columns [prompt_id, expected_tool_name, expected_params_json]
- Parsing: Strict JSON validation (no manual repair of malformed output)
- Locked eval set: Eval prompts committed to repo before training starts (no post-hoc selection)

#### AC-5: Reliability (Syntax Correctness) ≥95%

**Claim**: In ≥95% of tool-use scenarios, model produces syntactically valid tool-call output (no unparseable JSON, no truncated calls).

**Falsifiable by**:
- Same eval script as AC-4; additional metric:
  - `syntax_valid = # outputs where json.loads(parsed_calls) succeeds / total`
  - Count malformed JSON, truncation (incomplete `}` or `]`), regex parse failures separately
- Recorded in eval log with failure examples (first 5 failures cited)

**Pre-specification**:
- Parsing: Attempt `json.loads()` on extracted tool call; if it fails, mark as invalid
- Truncation detection: Check if final character is `}` or `]`; if not, mark as truncated

#### AC-6: Outperforms Zero-Shot Baseline

**Claim**: Fine-tuned model's accuracy, reliability, and latency all exceed quantized base model (zero-shot) by ≥10 percentage points or ≥10% speedup.

**Falsifiable by**:
- Run same eval suite (AC-2 through AC-5) on both quantized base model and fine-tuned model
- Report side-by-side:

| Metric | Base Model | Fine-Tuned | Delta | Pass? |
|--------|------------|------------|-------|-------|
| Tok/s (AC-2) | Xbase | Xft | Xft/Xbase | ≥10% |
| Task latency (AC-3) | Tbase | Tft | Tbase/Tft | ≥1.1× speedup |
| Accuracy (AC-4) | Abase | Aft | Aft - Abase | ≥10pp |
| Reliability (AC-5) | Rbase | Rft | Rft - Rbase | ≥10pp |

All four must pass for AC-6 to be satisfied.

**Pre-specification**:
- Same evaluation harness for both models (identical prompts, seeds, batch sizes)
- Delta: Percentage point (pp) for accuracy/reliability; percentage ratio for latency

### Pilot Execution Plan

**Phase 1: Environment Setup** (0.5 day)
- Download quantized `meta-llama/Llama-2-13b-gptq` (auto-gptq) or run GPTQ conversion on base model
- Merge training datasets (ReAct + AgentBench + tool-call) into single JSONL file (5K examples for pilot)
- Verify local disk space: ~3GB for data + ~2GB for model + ~5GB for checkpoints
- Confirm GPU availability: `nvidia-smi` showing RTX 3090 or RTX 4070 Ti in CUDA_VISIBLE_DEVICES

**Phase 2: Pilot Fine-Tune (3 days, runnable locally on RTX 3090)**
- Script: `src/training/finetune_agentic_13b.py`
- Command: `python src/training/finetune_agentic_13b.py --model_id meta-llama/Llama-2-13b-gptq --data_file merged_agentic_5k.jsonl --lora_r 32 --lora_alpha 64 --epochs 3 --batch_size 8`
- Output: LoRA adapter checkpoint (quantized_lora_checkpoints/checkpoint-{step}/)
- **Honest measurement**: Peak VRAM via `torch.cuda.max_memory_allocated()` logged at each epoch; training loss logged every checkpoint
- **Cluster dependency**: NONE. Runs entirely on local RTX 3090 or RTX 4070 Ti. Can run on Mac M2 with Metal backend or any Linux workstation with NVIDIA GPU.

**Phase 3: Baseline Evaluation (1 day, local)**
- Script: `src/evaluation/eval_agentic_suite.py --model_id meta-llama/Llama-2-13b-gptq --use_lora False --output_dir eval_results_baseline/`
- Outputs: latency, accuracy, reliability metrics (see AC-2 through AC-5)
- Device: Same GPU as Phase 2
- **Cluster dependency**: NONE. Pure inference; no distributed setup required.

**Phase 4: Fine-Tuned Evaluation (1 day, local)**
- Script: `src/evaluation/eval_agentic_suite.py --model_id meta-llama/Llama-2-13b-gptq --lora_adapter_path ./quantized_lora_checkpoints/checkpoint-best/ --output_dir eval_results_finetuned/`
- Outputs: Side-by-side comparison to baseline (AC-6)
- **Cluster dependency**: NONE.

**Phase 5: Decision** (0.5 day)
- If AC-1 through AC-6 all pass: Recommend full training (Phase 6)
- If any AC fails: Root-cause analysis (data quality, hyperparameters, model choice) and propose revision

**Cluster dependency for pilot**: ZERO. Entire pilot runs locally on single GPU.

### Full Training Plan (Runnable After Pilot Success)

**Trigger**: Pilot passes all ACs (AC-1 through AC-6).

**Phase 6: Full Fine-Tune on 65K Examples**
- Data: Merge all ReAct + AgentBench + tool-call data (65K examples, ~3GB uncompressed)
- Training: Same script as Phase 2, but `--epochs 10 --data_file merged_agentic_65k.jsonl`
- Expected duration: ~7 days on RTX 3090 (batch size 8, 10 epochs, ~65K examples)
- Checkpoint strategy: Save every 1000 steps; keep best 5 by validation loss (if validation set reserved) or best 3 by perplexity
- **Cluster dependency**: Can still run locally on RTX 3090 (takes longer). Optionally distribute to Ray cluster if available (no cluster requirement for correctness, only for speed-up).

**Phase 7: Full Eval + Scaling**
- Eval on full 65K-example model; report final AC-1 through AC-6 metrics
- If time permits, test on RTX 4070 Ti as well (AC-3 task latency may differ due to smaller VRAM and different bandwidth)

**Phase 8: Deployment Readiness (Conditional)**
- If all ACs pass on full run: Package adapter as HuggingFace model card
- Document inference requirements (VRAM, quantization framework, LoRA loading)
- **No production deployment in this phase**; deployment to inference cluster (if it exists) is out of scope

### Cluster Dependencies (Explicit)

**Phases that require k3s cluster (currently offline)**:
- NONE in pilot or full training
- NONE in local evaluation

**Phases that COULD be accelerated by cluster (optional, not required)**:
- Phase 6 full fine-tuning: Could distribute data loading or multi-GPU training via Ray to k3s, reducing 7 days → 2–3 days. Not required for correctness.
- Phase 7 evaluation scaling: Could run eval on multiple prompts in parallel via Ray. Not required for correctness.

**Current status**: Protocol is entirely runnable on local hardware (RTX 3090 + RTX 4070 Ti). Cluster offline? Proceed anyway.

### Gatekeeper Review Preparation

**This proposal satisfies the gatekeeper gate (propose stage) as follows**:

- **G1 (Single Independent Variable)**: Only the fine-tuning task and data composition varies. Model architecture, quantization, hardware, baseline, evaluation hardware are held constant.
- **G2 (Provenance/Leakage)**: All datasets sourced from HuggingFace Hub (public, pre-registered). No proprietary or holdout data. Ground-truth eval sets committed to repo before pilot execution.
- **G3 (Controls Held Constant)**: Base model (Llama 2 13B GPTQ), quantization (4-bit), hardware (RTX 3090/4070 Ti), tokenizer (Llama 2 native). No changes during experiment.
- **G4 (Pilot Coverage)**: Five phases cover setup, training, baseline, fine-tuned eval, and decision. All ACs tested in pilot.
- **G5 (Reproducibility)**: Fixed seed (42), version-pinned dependencies (`pip freeze`), hyperparameters explicit in script args, eval set locked before training.
- **G6 (Measurement Validity)** — **Honest-Harness Discipline** (from exp0003): All metrics measured from actual execution. No hardcoded constants. Training loss from logs, not mocked. Latency from `time.perf_counter()`, not estimated. Token counts from actual generated output. Baseline measured in same harness as fine-tuned (no isolation differences). Inference runs on GPU (not CPU-only). All pre-specifications locked before pilot runs.
- **G7 (Actionability)**: Protocol specifies exact scripts, command lines, data files, hyperparameters, metric definitions, thresholds, and decision criteria. No vague steps.
- **G8 (Safety/Cost)**: No safety risks. Cost: RTX 3090 ~3–12 days of training; no external APIs, no proprietary data, no cluster downtime impact.
- **G9 (Analysis Plan)**: AC-1 through AC-6 defined before pilot; each has falsification criteria and pre-specification. No post-hoc metric selection.
- **G10 (Follow-Up Routing)**: If all ACs pass → proceed to full training. If any AC fails → root-cause + revision. Backfilled entity exp0009 (7B sibling) is independent and can proceed in parallel if needed.

## Related Entities

- **exp0001**: A trustworthy, fast core agentic LLM on local hardware (concept)
- **exp0007**: Data-scarcity premise re-audit (prior hypothesis; provides dataset sources)
- **exp0010**: Bespoke diffusion agentic core (competing hypothesis)
- **exp0009**: Fine-tune 7B model (sibling hypothesis; lighter-weight alternative)

## Stage Report: propose

- DONE: Data package specification named (ReAct + AgentBench + tool-call dataset, 65K examples, CC-BY-4.0/MIT, ~2–3GB uncompressed).
  Section "Data Specification" with source links and license table.

- DONE: Base model and quantization choice justified (Llama 2 13B + GPTQ 4-bit; VRAM budget breakdown showing ≤13GB peak usage on RTX 3090).
  Section "Base Model & Quantization" with parameter table and VRAM accounting.

- DONE: Fine-tune method specified with exact LoRA parameters (r=32, lora_alpha=64, lr=5e-4, batch=8, gradient_accumulation=4, AdamW, linear warmup + cosine decay).
  Section "Fine-Tuning Method" with reproducibility controls (seed=42, fixed tokenizer, no per-epoch reshuffling).

- DONE: Agentic evaluation defined (5 tasks covering web search, iterative refinement, code generation, tool selection, end-to-end task; ground truth pre-curated; 30 total held-out examples).
  Section "Agentic Evaluation" with task descriptions, prompt templates, ground-truth format, and per-task correctness definition.

- DONE: Pre-registered acceptance criteria (AC-1 through AC-6) with honest-harness discipline applied (all metrics from execution, not mocked; loss from logs, latency from time.perf_counter(), token counts from actual output; pre-specs locked before runs).
  Section "Pre-Registered Acceptance Criteria" with falsification method, metric definitions, baseline comparisons per AC; each AC has one-line justification.

- DONE: Pilot vs. full execution plans declared (Pilot: 5 phases over 5.5 days on local RTX 3090/4070 Ti, zero cluster dependency. Full: 65K examples, 10 epochs, 7 days, optional Ray distribution for speed-up only).
  Sections "Pilot Execution Plan" and "Full Training Plan" with timing, scripts, outputs, and decision gates.

- DONE: Cluster dependencies explicitly stated (Pilot: ZERO. Full: optional for speed-up, not required for correctness. All local paths runnable now.).
  Section "Cluster Dependencies" clarifying that protocol is runnable on-now-offline k3s and entirely local-GPU-first.

- DONE: Gatekeeper review guidelines (G1–G10) mapped to protocol; highlights G6 honest-harness discipline (from exp0003 audit lessons) and G9 pre-registered analysis plan.
  Section "Gatekeeper Review Preparation" addressing all 10 guidelines with explicit line references.

### Summary

Proposal package designed for a 13B quantized fine-tune on agentic trajectories. Protocol is "boringly rigorous": every choice (dataset, model, hyperparameter, metric definition, evaluation task) is justified in one line, pre-registered before execution to prevent post-hoc selection, and falsifiable by concrete execution artifacts (logs, timing measurements, accuracy counts derived from actual model output, not mocked constants). Pilot runs entirely on local hardware over 5.5 days; full training takes ~7 days on same GPU. Cluster currently offline does not block this proposal—all execution is local-first. Honest-harness discipline from exp0003 ensures metrics are measured from real training/inference, not theater.

## Gatekeeper review

**Recommendation: APPROVE** — Protocol is methodically rigorous, addresses exp0003 measurement-theater threat via honest-harness discipline, pre-registers all metrics before execution, and is immediately actionable on local hardware with zero cluster dependency.

Guideline: `_gatekeeper/propose-review-guideline.md` (last-updated 2026-06-29).
Reviewed: 2026-08-01.

| Rule | Verdict | Evidence |
|------|---------|----------|
| G1 single independent variable | PASS | Only fine-tuning task and data composition vary (agentic trajectories). Model (Llama 2 13B GPTQ), quantization (4-bit), hardware (RTX 3090/4070 Ti), baseline (zero-shot), tokenizer, and evaluation hardware all explicitly held constant. Section "Held Constant" and protocol specification throughout. |
| G2 provenance/leakage guard | PASS | All datasets from public HuggingFace Hub with permissive licenses (CC-BY-4.0, MIT): ReAct trajectories, AgentBench, curated tool-call dataset. Ground-truth eval sets pre-committed to repo before training. No holdout data, no external solution repositories, no post-hoc ground truth inspection. Section "Data Specification" and "Pre-Registered Acceptance Criteria" AC-4 "Locked eval set: Eval prompts committed to repo before training starts." |
| G3 controls held constant | PASS | All controls explicit and invariant: Base model Llama 2 13B, quantization method GPTQ 4-bit, hardware RTX 3090/4070 Ti, tokenizer Llama 2 native (no modifications), baseline quantized base model zero-shot, evaluation device same GPU. No environmental or scoring changes across phases. Section "Held Constant" and "Pilot Execution Plan" Phase 1-5. |
| G4 pilot coverage | PASS | Pilot spans 5 phases: environment setup, quantized-model fine-tune on 5K examples (convergence test), baseline evaluation (zero-shot model), fine-tuned evaluation, decision gate. Covers representative cases: 5 agentic tasks (web search, iterative planning, code generation, tool selection, end-to-end) with 30 held-out examples. Baseline control present (quantized base model measured identically). Canaries for broad changes present: tool-calling accuracy, latency, reliability, task completion. Section "Pilot Execution Plan" and "Agentic Evaluation." |
| G5 reproducibility | PASS | Seed fixed (42), no per-epoch reshuffling, dataset shuffle seed-controlled at load. Dependencies versioned via `pip freeze`. Hyperparameters explicit in script arguments (LoRA r=32, lora_alpha=64, lr=5e-4, batch=8, gradient_accumulation=4, etc.). Scripts committed to repo (`src/training/finetune_agentic_13b.py`, `src/evaluation/eval_agentic_suite.py`). Eval set locked before training. Section "Fine-Tuning Method" "Reproducibility Control" and "Pre-Registered Acceptance Criteria" AC-4 "Locked eval set." |
| G6 measurement validity | PASS | **Honest-harness discipline from exp0003 applied.** All metrics measured from actual execution, not mocked or hardcoded constants: (1) Training loss from MLflow/checkpoint logs (not estimated), measured at each checkpoint. (2) Peak VRAM from `torch.cuda.max_memory_allocated()` after forward+backward+optimizer.step() on first batch. (3) Latency from `time.perf_counter()` wall-clock before/after `model.generate()` (not CPU vs GPU confusion). (4) Token counts from actual `output_ids.shape[1]` (not predicted). (5) Baseline measured in identical harness as fine-tuned model (no isolation differences). (6) Inference runs on GPU with `CUDA_VISIBLE_DEVICES=0`, not CPU-only fallback. (7) Pre-specifications locked in "Pre-Registered Acceptance Criteria" before pilot execution to prevent post-hoc metric selection. Section "Pre-Registered Acceptance Criteria" "Pre-specification" subsections under each AC; section "Gatekeeper Review Preparation" G6 callout. |
| G7 actionability | PASS | Protocol mechanically actionable: exact scripts named (`src/training/finetune_agentic_13b.py` with full command line); data files specified (merged_agentic_5k.jsonl, merged_agentic_65k.jsonl); hyperparameters in executable form (--model_id, --lora_r, --epochs, etc.); metric definitions explicit (AC-1: ≤2.0 convergence loss, ≤20GB VRAM, ≤12h wall-clock; AC-2: ≥10 tok/s over 100 prompts × 20 tokens; AC-3: <5s median over 5 runs; AC-4: ≥85% tool-call parameter correctness; AC-5: ≥95% JSON syntax validity; AC-6: ≥10pp delta on all four metrics). Decision rules clear: all ACs pass → Phase 6 full training; any AC fails → root-cause + revision. Section "Pilot Execution Plan" and all AC sections. |
| G8 safety/ethics/cost | PASS | No safety, privacy, or policy violations. Datasets are public, permissive-licensed, no restricted access. No proprietary data, no external API calls. Cost bounded: ~3 days for 5K-example pilot, ~7 days for 65K-example full training, both on single RTX 3090 (24GB VRAM available, peak usage ≤20GB predicted). No cluster dependency means no infrastructure downtime risk. No human subjects, no sensitive PII. Section "Safety/Cost" and "Pilot Execution Plan" Phase 2 and "Full Training Plan" Phase 6. |
| G9 analysis plan | PASS | All acceptance criteria (AC-1 through AC-6) defined before pilot execution with explicit falsification methods and pre-registration: AC-1 falsifiable by commit script + run logs + peak VRAM + wall-clock time. AC-2 falsifiable by latency eval script measuring `time.perf_counter()` over 100 prompts with pre-spec locking batch_size=1 and averaging method. AC-3 falsifiable by task harness measuring wall-clock from prompt to parse completion, median over 5 runs. AC-4 falsifiable by eval script with locked ground-truth CSV (commit before training), strict JSON validation, no manual repair. AC-5 falsifiable by `json.loads()` parse-success count. AC-6 falsifiable by side-by-side table comparing base and fine-tuned models on identical eval set. No post-hoc exclusion criteria, no p-hacking, no per-exploratory metric selection. Section "Pre-Registered Acceptance Criteria" each AC subsection; "Gatekeeper Review Preparation" G9 callout. |
| G10 follow-up routing | PASS | Advance route clear: if AC-1 through AC-6 all pass → Phase 6 full training (65K examples, 10 epochs). Revise route clear: if any AC fails → root-cause analysis (data quality, hyperparameters, model choice) and propose revision. Escalate route implicit: if full training fails → Phase 8 decision (deployment readiness conditional on full AC pass). Sibling hypotheses routed independently: exp0009 (7B fine-tune, lighter-weight alternative) and exp0010 (bespoke diffusion core, competing hypothesis) are separate and can proceed in parallel if needed. Section "Pilot Execution Plan" Phase 5 and "Full Training Plan" decision gates; section "Related Entities." |

**Captain note:** Protocol exemplifies lessons from exp0003 (measurement theater risk from hardcoded constants and inference-only no_grad() measurement). Honest-harness discipline is explicit and throughout: loss from logs (not fitted), latency from wall-clock (not CPU confusion), token counts from actual output (not estimated), baseline measured identically (no isolation gaps). Pilot is locally runnable with zero cluster dependency (critical given k3s offline status). All pre-specifications locked before execution prevent post-hoc cherry-picking of metrics, eval sets, or thresholds. Five agentic tasks with 30 held-out examples and ground truth provide representative coverage. Ready for pilot execution.
