# mnemosyne / diffusion_model — ARCHITECTURE (draft, evidence-based)

Read-only audit of `/home/user/development/diffusion_model` at commit
`7252fda` (2026-08-01), 98 commits, 97 dirty working-tree entries.
Every claim below cites `file:line` or a commit sha. Where a component is
described only in docs or config and has no working code path, this document
says so.

Status vocabulary used per component:

- **IMPLEMENTED + USED** — real code, reachable from an entry point that
  something else (script, k8s manifest, test) actually invokes.
- **IMPLEMENTED + VESTIGIAL** — real code, no live caller; superseded or
  abandoned.
- **SCAFFOLDING** — structure exists (classes, config, manifests) but the
  behaviour is stubbed, simulated, synthetic, or syntactically broken.

---

## 0. Shape of the repository

| Area | Size | Note |
|---|---|---|
| `src/` | 102 `.py`, 41,079 LOC | the coherent core |
| root-level `.py` | ~55 files | training launchers, PMA variants, ad-hoc tests |
| root-level `.yaml` | ~35 files | k8s/RayJob manifests never moved into `k8s/` |
| `k8s/` | 454 files | manifests, 12 subdirs incl. `archived/`, `experimental/` |
| `k3s-setup/` | 141 files, mostly `.sh` | cluster bring-up / GPU runtime debugging |
| `scripts/` | 234 files (151 `.py`, 80 `.sh`) | deploy, dataset, benchmark, training |
| `docs/` | 160 `.md` across 12 subdirs | design corpus + research + experiment records |
| `external/llama.cpp` | 88 MB | git submodule (`.gitmodules`), 80% of on-disk size |
| `tests/` | 42 `test_*.py` | unit + integration + infrastructure |

The repository's own `CLAUDE.md:30` states the self-assessment plainly:
"perhaps 80% of the repo is orchestration sediment ... The actual model code
(`src/models/`, `src/training/`, `tests/`) is a much smaller and more coherent
fraction."

Two eras are visible in history: 54 commits in 2025-07 (all the code), then 12
in 2026-07 and 32 in 2026-08 which touched **only** `docs/research/**` and
`.gitignore` (`git log --since=2026-01-01 --name-only` → 86 path hits under
`docs/research`, zero source files). The 2026 "spacedock ensign" experiment
protocol therefore produced no code changes in this repo; it is a documentation
layer over a code base frozen at 2025-07-26 (`b1481df`).

Packaging identity is stale: `pyproject.toml:6` still declares the project as
`mercury-diffusion` v2.1.0 with `Homepage = https://github.com/mercury-team/mercury-diffusion`
(`pyproject.toml:70`) — a URL that is not Norman's and not live. Console scripts
`mercury-generate`, `mercury-visualize`, `mercury-chat` (`pyproject.toml:76-80`)
point at root modules `generate.py`, `visualization_demo.py`,
`conversational_demo.py` that **do not exist** at the repo root. Only
`mercury-train = "train:main"` resolves.

---

## 1. Training stack

### 1.1 SEDD (Score Entropy Discrete Diffusion) — IMPLEMENTED + USED (core)

The one genuinely complete research implementation in the repo. It follows Lou,
Meng & Ermon (2023) and is split across four modules:

- `src/models/sedd_graphs.py:24` `Graph` ABC, `:109` `Uniform`, `:171`
  `Absorbing`, `:276` `ContinuousTimeDiscreteDiffusion`, factories at `:406`,
  `:427`. Real transition-rate matrices, not stubs.
- `src/models/sedd_losses.py:23` `ScoreEntropyLoss` (denoising score entropy,
  log-space stabilised), `:256` `DiffusionWeightedScoreEntropyLoss`, `:331`
  `ConcreteScoreNetwork` (backbone + time embedding → score head), `:416`
  `create_sedd_loss`.
- `src/models/sedd_sampling.py:26` `DiscreteTweedie` implementing Theorem 4.1,
  plus `SEDDSampler` / `create_sedd_sampler`.
- `src/models/sedd_model.py:32` `SEDDConfig(PretrainedConfig)`, `:80`
  `SEDDModel(PreTrainedModel)`, `:429` `create_sedd_model`, `:439`
  `create_sedd_for_code_generation`.

Evidence of use: `src.models.sedd_model` is imported by 19 files, `sedd_losses`
by 14, `sedd_sampling` by 11 (AST import census across 404 non-`external` Python
files). Unit tests exercise it: `tests/unit/test_sedd_implementation.py`,
`tests/unit/test_advanced_sampling.py`, `tests/integration/test_sedd_e2e.py`.

Note a naming collision that matters when reading the code: there are **two**
classes called `SEDDTrainer` — `src/models/sedd_model.py:341` (a self-contained
HF-style trainer for `SEDDModel`) and `src/training/trainer.py:77` (the
strategy-pattern trainer used by `train.py`). They are unrelated.

Supporting SEDD modules, all real code but with thin usage: `sedd_infilling.py`
(1 referrer), `sedd_graphs.py` (2), `sedd_enhanced_embeddings.py` (2),
`sedd_neurosymbolic_integration.py` (4), `refactored_sedd.py` (2 — an
alternative refactor of the same model that was never adopted).

### 1.2 Unified trainer + strategy pattern — IMPLEMENTED + USED

`train.py` is the intended single entry point; its docstring says it "replaces
16+ training scripts using strategy pattern" (`train.py:5`). It dispatches:

- `--mode=local` → `src/training/strategies.py:236` `LocalStrategy`
- `--mode=ray` → `src/training/strategies.py:376` `RayStrategy` (wraps the model
  in `DistributedDataParallel` at `strategies.py:437`)
- multi-stage configs → `src/training/staged_trainer.py:79` `MultiStageTrainer`
  (`train.py:142-149`)
- single-stage → `src/training/trainer.py:77` `SEDDTrainer` (`train.py:162-164`)

`train.py` is the most-referenced entry point in the deployment layer: scanning
`k8s/**` and `scripts/*.sh` for `python … .py` invocations yields **36
references to `train.py`**, more than any other target.

Important detail about what actually gets trained: both strategies build a
**GPT-2 backbone** (`GPT2Model`) wrapped in `ConcreteScoreNetwork`
(`strategies.py:270-295` local, `:408-433` ray). The bespoke
`MnemosyneModel`/`SEDDModel` architectures are *not* what `train.py` trains.

Hard-coded infrastructure endpoints live in the entry point itself:
`train.py:41-58` writes `MLFLOW_TRACKING_URI` / `MLFLOW_S3_ENDPOINT_URL`,
defaulting to `http://<gpu-host>:30500` and `:30333` when not in Kubernetes.
This is a publication blocker (LAN IPs, `AWS_ACCESS_KEY_ID="any"`).

### 1.3 Asynchronous heterogeneous-GPU training via model averaging (ByteDance PMA)

This is the most interesting systems idea in the repo and also the most
duplicated. The motivation is in `CLAUDE.md:27` — one Linux workstation with two
**heterogeneous** GPUs (RTX 4070 Ti 12 GB + RTX 3090 24 GB), which makes
synchronous data parallelism straggler-bound; PMA trains independent replicas
and periodically averages weights instead.

**IMPLEMENTED + USED (library form):** `src/training/pma_handler.py`
- `:22` `PMAConfig` — EMA decay 0.9999, checkpoint interval, a step-indexed
  merge schedule `{2000:[0.5,0.5], 4000:[0.6,0.4], …}` (`:31-38`), constant-LR
  windows (`:41-47`), ByteScale flags (`:50-52`).
- `:62` `ByteDancePMAHandler` with `:105` `_create_ema_model`, `:167`
  `update_ema`, `:197` `save_checkpoint`, `:226` `try_merge_checkpoints`,
  `:294` `get_lr_override`.
- Wired into the main trainer behind a soft import: `src/training/trainer.py:30-36`
  (`PMA_AVAILABLE`), and into staged training at
  `src/training/staged_trainer.py:665` `_bytedance_pma_merge`.

**IMPLEMENTED + VESTIGIAL (root-level duplicates).** Nine root scripts implement
overlapping versions of the same idea, all committed 2025-07-22/23 in two
commits (`607c790`, `600c8e4`):

| File | LOC | Character |
|---|---|---|
| `bytedance_pma_coordinator.py` | 468 | multiprocess coordinator, `train_single_model` `:87`, `merge_checkpoints` `:264` |
| `bytedance_pma_production.py` | 644 | "full implementation with all features and bug fixes" |
| `bytedance_pma_production_fixed.py` | 650 | same, plus PyTorch 2.6 `weights_only` fix |
| `bytedance_pma_production_enhanced.py` | 1014 | + MLflow, OOM recovery, memory monitoring |
| `bytedance_pma_bytescale_partitioned.py` | 915 | + sequence-aware partitioning, claims "7.89x speedup" in its docstring (`:4`) |
| `bytedance_pma_working.py` | 203 | "demonstrates the key concepts without the bugs" |
| `bytedance_pma_with_recovery.py` | 188 | OOM recovery wrapper |
| `bytedance_pma_pooling_correct.py` | 231 | **the actually-asynchronous one**: `PMAPoolingCoordinator:18`, per-GPU checkpoint discovery `:30`, timer-driven pooling, "no hard synchronization" (`:4`) |
| `bytedance_pma_simple_demo.py` | 186 | toy demo |

Plus eight `run_bytedance_*.py` / `start_bytedance_training.py` launchers and
three more PMA scripts under `scripts/` (`bytedance_pma_correct.py`,
`bytedance_pma_job.py`, `bytedance_true_pma.py`). There is no README or manifest
declaring which of these is canonical. My reading: `pma_handler.py` is the
distilled library, `bytedance_pma_pooling_correct.py` is the conceptual
end-state (asynchronous pooling), and the `production*` family is dead
iteration.

On the `7.89x` figure: `docs/BYTESCALE_RESULTS.md:15-18` derives it from two
wall-clock numbers ("~9 minutes" vs "~1.14 minutes") for runs on 2025-07-22
07:34–07:49, i.e. a total window of ~15 minutes including dependency install.
The only pointer to underlying data is MLflow experiment 44 on the LAN host
(`docs/BYTESCALE_RESULTS.md:32`), which is not in the repository. The document
then claims the result is a "perfect match" to the ByteScale paper's predicted
7.89x (`:54-56`) — an exact three-significant-figure agreement between a paper's
cluster-scale prediction and a 1-minute two-GPU home run, which is not
credible as stated. **No run log, MLflow export, or JSON artifact backs this
number in-tree.** Treat it as unverified.

Two further root duplicates for the same problem via plain DataParallel:
`mnemosyne_dataparallel_training.py` (353) and
`mnemosyne_dataparallel_optimized.py` (410).

### 1.4 Curriculum / staged training

**`src/training/staged_trainer.py` — IMPLEMENTED, PARTLY SCAFFOLDING.**
`MultiStageTrainer:79` reads a stage list from YAML (`:103`), builds per-stage
dataloaders (`:173`), applies per-stage optimizations (`:295`), trains stages
(`:416`), then merges checkpoints (`:570`, PMA merge at `:665`). But the dataset
layer degrades to fiction: `:237 _load_dataset` contains
`# Placeholder - implement actual dataset loading` (`:247`), and on any failure
`:232` logs "Falling back to placeholder dataset". `_apply_special_feature:320`
is `# Placeholder for actual implementation` (`:317`).

**`configs/staged_training_production.yaml` — CONFIG ONLY (PLANNED).** It
specifies a SmolLM3-style 3-stage mixture (85/12/3 → 75/15/10 web/code/math)
over `fineweb-edu`, `the-stack-v2`, `finemath`, with `duration_tokens:
10000000` annotated `# 100B tokens` (`:20` — the comment and the value disagree
by 4 orders of magnitude). No checkpoint or metric artifact from this pipeline
exists in-tree (`checkpoints/` and `optimization_results/` are empty
directories; `models/gpu_trained_model/` is empty).

**`scripts/train_clean_end_to_end_stages_1_10.py` (1261 LOC) — SCAFFOLDING.**
This is the "10-stage pipeline" that k8s manifests and docs refer to
(`k8s/stages/clean-end-to-end-stages-1-10.yaml`, 12 invocation references). It
defines its own `TransformerModel` and does **not** import `src/`. Its training
data is a hard-coded dict of literal Python source strings per stage —
`DataGenerator:549` with `_get_synthetic_patterns:568`, `_get_real_patterns:581`
("Stage 2: Real data patterns" = 7 hand-written code lines), through
`_get_safety_patterns:668`. Losses are stage-gated heuristics (`:791-807`).
Anything this script reported is a measurement of memorising ~80 strings, not
language modelling. This is the strongest single piece of evidence for the
2026-08 finding recorded in commit `6b25acd` ("conclude: exp0003 REJECTED — HRM
contradiction moot, all metrics theater").

### 1.5 Bespoke model architectures — IMPLEMENTED + LARGELY VESTIGIAL

- `src/models/mnemosyne_model.py:302` `MnemosyneModel`, `:563`
  `MnemosyneWithDiffusion`, with rotary embeddings (`:106`), size presets
  (`:680-729`). Real, tested (`tests/unit/test_mnemosyne_model.py`), but not
  reachable from `train.py` (which builds GPT-2 instead).
- Titans-style memory: **five** competing implementations —
  `mnemosyne_memory.py` (578), `mnemosyne_memory_integrated.py` (499),
  `mnemosyne_memory_scaled.py` (708), `mnemosyne_memory_preconditioning.py`
  (438), `simplified_memory.py` (346). Header at `mnemosyne_memory.py:1-7`
  cites the Titans paper.
- `src/models/mercury.py:24` `MercuryModel` + `mercury_optimized.py` (684) +
  `mercury_parallel_generation.py` — the parallel-generation line of work.
- `src/models/ttrl_test_time_rl.py` (834), `neurosymbolic_reasoning.py` (610),
  `surprise_policy.py` (568, **zero referrers**), `smollm3_sedd.py` (zero
  referrers), `syntax_aware_masking.py`, `ar_to_diffusion_adapter.py`.
- Root-level `models/` (outside `src/`) holds a second, parallel family:
  `smollm_sedd.py:14` `SmolLMSEDD` (freeze SmolLM2-135M, train a diffusion head
  — the "brain transplant" demo), plus `smollm_sedd_{advanced,mercury,
  neurosymbolic,tim}.py` and three HRM variants
  (`hrm_true_implementation.py:15` `TrueHRMConfig`, `hrm_enhanced_sedd.py`,
  `hrm_with_act_supervision.py`), 4,219 LOC total. These are imported by k8s job
  manifests, not by `src/`.

Ten `src/` modules have **zero** referrers anywhere in the repo:
`training/gpu_optimized_trainer.py`, `training/smollm3_dataset_loader.py`,
`training/ray_tune_integration.py`, `training/train_ar_diffusion_adapter.py`,
`training/mnemosyne_training_schedule.py`, `training/train_smollm3_stage1.py`,
`models/smollm3_sedd.py`, `models/surprise_policy.py`, `data/smollm3_dataset.py`,
`generation/generation_api.py`.

### 1.6 Code-health defect worth flagging

A bulk edit in commit `72bd7f8` (2025-07-21, subject: "feat: add remaining Python
files with syntax issues") injected `from ..utils import DeviceManager` at
arbitrary positions into ~10 files. Two of them are **syntactically invalid and
cannot be imported at all**:

- `src/training/ray_tune_integration.py:471` — `unexpected indent`, the import
  landed inside an `if __name__ == "__main__":` block.
- `src/training/train_smollm3_stage1.py:714` — same failure inside an `except`
  block.

(AST-parse of all 404 non-`external` Python files: exactly these 2 fail.) Both
are also zero-referrer modules, so nothing breaks today — but it means the Ray
Tune HPO path and the SmolLM3 stage-1 trainer have been dead since 2025-07-21.

---

## 2. Ray / k3s orchestration

**Topology (documented, not verifiable from this checkout):** `CLAUDE.md:45-49`
— k3s single node `ndn-master` on the Linux workstation `<gpu-host>`, GPUs
RTX 4070 Ti (12 GB) + RTX 3090 (24 GB), `runtimeClassName: nvidia` mandatory,
`/fast` node-local cache, NAS as the storage tier. Git remotes match: `origin`
= `ssh://ndn@<gpu-host>/~/git/diffusion_model.git`, `forgejo` =
`ssh://git@<nas-host>.local:2223/ndn/diffusion_model.git`. No public remote.

- **KubeRay cluster spec — IMPLEMENTED.** `k8s/production/ray-cluster-simple.yaml`
  — `RayCluster` `scatter-gather-ray` in ns `ray-cluster`, ray 2.47.1,
  head + 2 GPU workers, `runtimeClassName: nvidia` (`:43`), 1 GPU each.
  Pinned to `ray==2.47.1` in `pyproject.toml:33`.
- **RayJob manifests — MASSIVE DUPLICATION.** `k8s/experimental/` alone holds
  ~20 ray job/cluster variants (`rayjob-titans-{v2,final,clean,production}.yaml`,
  `raycluster-gpu{,-fixed,-enabled}.yaml`, …), plus ~15 more RayJob YAMLs
  loose at the repo root (`proper-ray-training{,-fixed,-heredoc}.yaml`,
  `sedd-training-{final,fixed,fixed-minimal,fixed-simple}.yaml`,
  `blended-stage1-{training,fast,fixed,with-deps}.yaml`, …). Naming is
  pure iteration history: `-fixed`, `-final`, `-simple`, `-working`.
- **Ray launchers at root — VESTIGIAL.** `ray_training.py` (292),
  `ray_simple.py` (99), `stage1_launcher.py` (141),
  `blended_stage1_launcher.py` (413), `run_ray_distributed_training.py`,
  `submit_integrated_training.py`. Docstrings state their purpose was to work
  around Ray worker import problems (`ray_training.py:4`, `ray_simple.py:4`) —
  a problem `RayStrategy` later solved in-library.
- **Ray Serve inference — SCAFFOLDING.** `src/serving/mnemosyne_serve.py` has
  real Ray Serve deployment structure and Prometheus metrics (`:22-33`) but
  `_tokenize_batch:196` returns `torch.randint(...)` random tokens with the
  comment "Simple tokenization placeholder". It cannot serve real text.
- **Ray Tune HPO — DEAD.** `src/training/ray_tune_integration.py` (493 LOC) is
  syntactically broken (§1.6) and unreferenced.
- **k3s bring-up — IMPLEMENTED + USED, historically.** `k3s-setup/` 141 files:
  `install-k3s-{nas,workstation}.sh`, `configure-nvidia-k3s*.sh`,
  `fix-cni-*.sh` (6 variants), `deploy-seaweedfs*.sh`, `install-kuberay.sh`.
  These are operational logs-as-scripts; the debugging arc (CNI conflict,
  nvidia runtime class, registry pull-through) is legible from filenames alone.
- **GitOps — SCAFFOLDING/ABANDONED.** `argocd/` (app manifests + Gitea
  integration), `helm/clean-training/` (one chart), `pulumi/ray-cluster.py` (one
  file). Three competing deployment paradigms, none dominant; `k8s/` raw
  manifests + `kubectl` are what `CLAUDE.md:124-155` actually documents.
- **Monitoring — IMPLEMENTED.** `monitoring/` 10 Grafana dashboard JSONs +
  `sedd_metrics.py`; `prometheus.yml` at root; MLflow via
  `src/tracking/mlflow_enhanced.py` (609) and
  `src/training/sedd_mlflow_metrics.py` (546, 5 referrers) — real MLflow
  logging, though `sedd_mlflow_metrics.py:503` notes one metric family is a
  placeholder.

---

## 3. Data pipeline

- **Exercism code corpus — IMPLEMENTED + USED.** `src/data/exercism_dataset.py:26`
  `ExercismDataset` on `BaseCodeDataset` with real splits/seeding, language and
  paradigm filters; 17 referrers, imported directly by
  `src/training/trainer.py:24`. Mirroring infrastructure exists at
  `infrastructure/nas-git-setup/exercism-mirror.sh` and `exercism_loader.py`.
  Two competing loaders alongside it: `exercism_loader_v2.py` (743, 1 referrer)
  and `exercism_wrapper.py`.
- **SmolLM3-style weighted mixing — IMPLEMENTED, THINLY USED.**
  `src/data/smollm3_dataloader.py:32` `SmolLM3DatasetMixer` uses HF
  `interleave_datasets` + `WeightedRandomSampler` (5 referrers).
  `infrastructure/smollm3_data_pipeline.py:1-15` describes an 11.2T-token
  three-stage pipeline with NAS storage and Ray parallel download. **No token
  counts, shard manifests, or cached-dataset artifacts exist in-tree** to show
  it ran at that scale; `datasets/` contains only 5 small hand-generated math
  JSONs (`datasets/specialized_math/*.json`, ~28 KB total).
- **Unified dataset — IMPLEMENTED, 1 referrer.** `src/data/unified_dataset.py:21`
  `UnifiedSEDDDataset` combining code + conversations + text.
- **Mock fallbacks — SCAFFOLDING.** `src/training/dataset.py:59` calls
  `_create_mock_dataset()` (`:139`, mock data generated at `:182-192`) whenever
  real loading fails. Combined with `staged_trainer.py:232`'s placeholder
  fallback, a training run can silently proceed on synthetic data. Any loss
  curve from this repo must be checked against which dataset path was live.
- **Duplication.** `src/data/dataset.py` and `src/training/dataset.py` are two
  different `Dataset` implementations with the same filename (md5s differ; one
  targets "Mnemosyne training", one "Mercury model training"). Similarly
  `src/data/base_dataset.py`, `cached_dataloader.py`, `text_dataset.py`,
  `conversation_datasets.py` each have ≤3 referrers.
- **Storage layer — IMPLEMENTED.** `infrastructure/seaweedfs_storage.py:12`
  `SeaweedFSStorage` (S3 API via boto3, cluster-internal endpoint),
  `infrastructure/s3_data_loader.py:24` `S3DatasetShard` / `:57` `RayS3DataLoader`
  / `:185` `S3CheckpointManager`, NFS PVCs at `k8s/storage/nfs-pvcs.yaml`.
- **Config sprawl.** 30 files in `configs/` plus `.j2` Jinja templates rendered
  by `scripts/render-k8s-configs.py`; 9 config modules in `src/config/` plus a
  10th `src/config.py` at package root (3,205 LOC of configuration classes for a
  code base of 41k LOC), including `mnemosyne_config.py`, `_v2.py`,
  `_networked.py`, `simplified_config.py`, `simplified_surprise_config.py`.

---

## 4. Evaluation path

- **Benchmark validators — IMPLEMENTED, NEVER SHOWN TO RUN.**
  `src/validation/` has five real validators (SWE-bench 478 LOC, MMLU 453, MBPP,
  HumanEval, GSM8K) behind `unified_benchmark_validator.py:38` `BenchmarkConfig`
  with all benchmarks enabled by default (`:43-45`). Callers exist:
  `scripts/test_all_benchmarks.py`, `scripts/train_1B_with_ttrl.py`,
  `scripts/train_integrated_pipeline.py`,
  `scripts/experiment_enhanced_embeddings.py`. **No results file from any of
  them is committed** — no `*_benchmark_results.json`, and
  `optimization_results/` is empty.
- **`src/evaluation/benchmark_suite.py` (675) — IMPLEMENTED, 2 referrers.**
  Titans-oriented long-context / memory / ablation harness; needs
  `sentence_transformers` (`:19`) which is not in `pyproject.toml` dependencies.
- **`evaluation/` (root) — separate 4-file suite:** `humaneval_runner.py`
  (real: HF `load_dataset`, subprocess execution of generated code),
  `comprehensive_evaluation_suite.py`, `creative_evaluation_suite.py`,
  `multilingual_evaluation_suite.py`. Duplicates `src/validation/` in intent.
- **HPO objectives are SIMULATED.** `src/optimization/presets/quality.py:108`
  `quality_objective_simulated` computes a score from a formula and converts it
  to a "loss" at `:152` (`simulated_loss = 4.45 - (final_score + 2) * 0.5`);
  `presets/performance.py:103` likewise "simulates performance metrics".
  `src/optimization/hyperparams.py:710` notes its Bayesian search is a
  placeholder. **Therefore `quality_results/optimization_results.json`
  (`best_score: -1.532`, `expected_loss: 1.532`, `"target_achieved": true`,
  200 Bayesian trials) is the output of a closed-form formula, not of training
  any model.** This number should not be published as a result.
- **The only real committed training artifact** is
  `sedd_small_training/training_results.json`: vocab_size 100, seq_len 16,
  hidden 64, 2 layers, 3 epochs — a toy comparison where SEDD reaches val loss
  4.8e-4 vs baseline 1.5e-2, at 16x the wall-clock (6.9 s vs 0.42 s per epoch).
  Its `generation.sedd_samples` are all-zero token sequences, i.e. the sampler
  collapsed. Honest to report as a smoke test; not a result.
- **Tests — IMPLEMENTED, RUN STATE UNKNOWN.** 42 test files;
  `tests/conftest.py` has been renamed to `conftest.py.old`, and there is no
  `.pytest_cache`, no CI workflow directory, and no `.venv` in the checkout. I
  did not execute them (read-only pass, and `torch` is not installed in any
  interpreter reachable here). Import census shows the tests target the SEDD
  core, mercury, discrete diffusion, transformer, memory, and the strategy
  trainer — i.e. the coherent part of `src/`.

---

## 5. Competing entry points (summary table)

| Purpose | Canonical | Competitors still present |
|---|---|---|
| Train | `train.py` (36 k8s/script refs) | `run_staged_training.py`, `stage1_launcher.py`, `blended_stage1_launcher.py`, `ray_training.py`, `ray_simple.py`, `scripts/train_clean_end_to_end_stages_1_10.py`, `scripts/train_integrated_pipeline.py`, `train_simple_math.py`, `training/train_full_monitoring.py`, `infrastructure/train_full_monitoring.py` |
| PMA | `src/training/pma_handler.py` | 9 root `bytedance_pma_*.py` + 8 `run_bytedance_*.py` + 3 in `scripts/` |
| CLI | `hermes.py` (882 LOC, "unified CLI") | `pyproject.toml` console scripts pointing at 3 missing modules |
| Model | `ConcreteScoreNetwork` over GPT-2 (what `train.py` builds) | `SEDDModel`, `MnemosyneModel`, `MercuryModel`, `models/smollm_sedd*.py` (5), `models/hrm_*.py` (3), `refactored_sedd.py` |
| Memory | — (none wired into `train.py`) | 5 Titans memory modules |
| Eval | `src/validation/unified_benchmark_validator.py` | `src/evaluation/benchmark_suite.py`, root `evaluation/` (4 files) |
| Deploy | raw `k8s/` + `kubectl` | ArgoCD, Helm chart, Pulumi |
| Config | `src/config/training_config.py` + `configs/*.yaml` | 9 other config modules, 30 YAMLs, `.j2` templates |

Also note ~14 root-level `test_*.py` files (`test_ray_quick.py`,
`test_dataset_simple.py`, `test_hf_auth.py`, …) that are ad-hoc probes, not
pytest tests, sitting next to a real `tests/` tree.

---

## 6. Honest one-paragraph summary

What exists and works: a faithful, tested SEDD implementation (graphs, score
entropy loss, Tweedie sampling) plus a strategy-pattern trainer that can run it
locally or on a KubeRay cluster against a GPT-2 backbone, a real PMA
checkpoint-averaging library aimed squarely at the heterogeneous-two-GPU
problem, an Exercism code-dataset loader with proper splits, five benchmark
validators, and a large amount of genuinely-used k3s/Ray/MLflow/Grafana
operational tooling. What is aspiration: the 11.2T-token SmolLM3 curriculum
(config only), the 10-stage pipeline (trains on ~80 hard-coded strings), Ray
Tune HPO (syntactically dead since 2025-07-21), Ray Serve inference (random
tokens for a tokenizer), the Titans memory / HRM / TTRL / neurosymbolic model
family (implemented but not reachable from the live training path), and every
numeric claim in the results docs — the `7.89x` ByteScale speedup and the
`quality_results` Bayesian optimum both trace to docstrings and simulated
objective functions rather than to run artifacts. The only committed training
artifact is a 64-hidden-unit toy whose sampler emitted all zeros.

---

### Publication blockers observed (read-only, not acted on)
1. LAN IPs and endpoints hard-coded in source (`train.py:41-58`) and across
   `k8s/**`, `k3s-setup/**`. Three env files are **tracked in git**:
   `.env.cluster`, `.env.storage`, `.env.example` (`git ls-files`), and
   `.env.cluster` defines `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`,
   `SEAWEEDFS_ACCESS_KEY`, `SEAWEEDFS_SECRET_KEY`, `LINUX_SSH`, `NAS_HOST`.
   Their values need review — and history rewriting, not just deletion —
   before any public push.
2. `pyproject.toml` identity is `mercury-diffusion` with a third-party GitHub
   URL; console scripts reference three non-existent modules.
3. `external/llama.cpp` submodule = 88 MB of the 110 MB checkout.
4. 97 dirty working-tree entries including a deleted stage report
   (`docs/research/stage-reports/ideate-exp0002-stage-report.md`) and 77
   untracked files.
5. Numbers in `docs/BYTESCALE_RESULTS.md`, `BYTEDANCE_PMA_RESULTS.md`,
   `CURRENT_IMPLEMENTATION_STATUS.md`, and `docs/HRM_PWA_PERFORMANCE_REPORT.md`
   need artifact-level verification or explicit "unverified" labels before
   publication.

*Audit performed read-only; no file in the repository was modified.*
