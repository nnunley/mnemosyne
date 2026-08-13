# Diffusion Model Project - Claude's Reference Guide

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## 🚨 CRITICAL: Read This First

This is my primary reference for working on the diffusion model project. Always check this document before making decisions or deployments.

### 🎯 SCOPE CREEP REMINDER
**FOCUS**: We are building a SmolLM → SEDD brain transplant demo in 2 weeks.
- ❌ NO hierarchical diffusion yet
- ❌ NO custom tokenizers yet
- ❌ NO TIM integration yet
- ❌ NO parallel branches yet
- ✅ YES to basic SmolLM + diffusion head + web demo
- See `/docs/FOCUSED_ROADMAP.md` for the plan
- If I suggest feature creep, redirect me to the roadmap!

### Essential Context
- **Cluster**: k3s on Linux workstation (<gpu-host>)
- **GPUs**: RTX 4070 Ti (12GB, GPU 0) + RTX 3090 (24GB, GPU 1)
- **CRITICAL**: Must use `runtimeClassName: nvidia` for GPU access
- **Working Directory**: `/home/user/development/diffusion_model`
- **Fast Storage**: `/fast` directory on node for caching

## My Command Toolbox

```bash
# ALWAYS start with this
export KUBECONFIG=/home/user/.kube/k3s-workstation-config

# Before any deployment, check resources
kubectl describe node ndn-master | grep -A20 "Allocated resources"
# If CPU requests >15 cores, clean up first!

# Check what's running
kubectl get pods -n ray-cluster
kubectl get rayjobs -n ray-cluster
kubectl get raycluster -n ray-cluster

```

## My Deployment Checklist

### Before Deploying ANYTHING:
1. **Check GPU is properly configured**:
   - ✅ `runtimeClassName: nvidia` in pod spec
   - ✅ GPU resource request: `nvidia.com/gpu: 1`
   - ✅ Environment variables set (CUDA_VISIBLE_DEVICES, etc.)

2. **Check resource availability**:
   ```bash
   kubectl describe node ndn-master | grep -A20 "Allocated resources"
   # CPU should be <15 cores requested
   ```

3. **Clean up if needed**:
   ```bash
   kubectl get pods -n ray-cluster | grep -E "(Error|Completed)"
   kubectl delete job --all -n ray-cluster  # If safe to do so
   ```

## 📁 YAML Configuration Management

### Working Configurations (Use These!)
```bash
# GPU Training with Titans + PMA (VERIFIED WORKING)
kubectl apply -f k8s/production/hybrid-titans-pma-simple.yaml

# Production Titans with chunking
kubectl apply -f k8s/production/titans-memory-chunked-training.yaml

# Full 10-stage pipeline
kubectl apply -f k8s/stages/clean-end-to-end-stages-1-10.yaml

# Individual stage (e.g., stage 6)
kubectl apply -f k8s/stages/stage6-titans-memory-mlflow.yaml

# Stage 2: ByT5 Multilingual with Streaming (RECOMMENDED)
kubectl apply -f k8s/stages/stage2-byt5-streaming.yaml
```

### YAML Organization (UPDATED!)
- **360 YAML files** organized into subdirectories
- **production/**: 5 verified working configs
- **stages/**: 11 files for 10-stage pipeline
- **experimental/**: 352 experimental configs
- **Cleanup completed**: Files now organized by purpose

### Before Creating New YAML
1. Check production/ first - maybe it already works!
2. Check experimental/ for similar attempts: `grep -l "your-feature" k8s/experimental/*.yaml`
3. Start from working template in production/
3. Don't create variants for minor changes - modify existing
4. Document results in filename or companion .results file

### Deploying Training

**For GPU training (ALWAYS use this pattern):**
```yaml
spec:
  template:
    spec:
      runtimeClassName: nvidia  # <-- I MUST HAVE THIS!
      containers:
      - image: rayproject/ray:2.47.1-py311-gpu
        resources:
          requests:
            nvidia.com/gpu: 1
            cpu: "1"  # Keep low!
            memory: "12Gi"
```

**Quick deployment:**
```bash
kubectl apply -f k8s/hybrid-titans-pma-simple.yaml
kubectl get pods -n ray-cluster -w  # Watch until running
```

### Monitoring Training

```bash
# Check if GPU is detected (CRITICAL!)
kubectl exec <pod-name> -n ray-cluster -- python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Watch logs
kubectl logs -f <pod-name> -n ray-cluster | grep -E "(Step|Loss|PPL|ETA|CUDA)"

# Check GPU usage
kubectl exec <pod-name> -n ray-cluster -- nvidia-smi
```

### When Things Go Wrong

**GPU not detected?**
- Check `runtimeClassName: nvidia` is present
- Verify image has GPU support (use ray:*-gpu images)
- Check CUDA environment variables

**Pod pending?**
```bash
kubectl describe pod <pod-name> -n ray-cluster | grep -A10 Events
# Usually "Insufficient cpu" - need to clean up
```

**High loss (>6)?**
- We're using synthetic data! Need real data (see below)

## Data Management

### Use /fast Directory!
```bash
# Check space
kubectl exec <pod-name> -n ray-cluster -- df -h /fast

# Pre-download datasets
kubectl exec <pod-name> -n ray-cluster -- python -c "
from datasets import load_dataset
# This caches to /fast and persists!
dataset = load_dataset('wikitext', 'wikitext-103-v1',
                       cache_dir='/fast/huggingface',
                       split='train')
print(f'Cached {len(dataset)} examples')
"
```

### Real Data is ESSENTIAL (Stage 2 FIXED!)
- **Current**: Synthetic data → Loss 6.7-8.4 (BAD!)
- **Target**: Real data → Loss 2.5-4.0 (GOOD!)
- **Fixed Stage 2**: Now uses WikiText-103 with GPT-2 tokenizer
- **Scale to**: OpenWebText, RedPajama

**Deploy fixed Stage 2:**
```bash
# Test tokenizers first (5 minutes)
kubectl apply -f k8s/stages/stage2-tokenizer-test.yaml

# Deploy with MULTIMODAL-READY ByT5 tokenizer (RECOMMENDED!)
kubectl apply -f k8s/stages/stage2-generic-multilingual.yaml

# Or English-only version (faster)
kubectl apply -f k8s/stages/stage2-real-data-fixed.yaml
```

**🌟 Multimodal Future**: ByT5 tokenizer is **byte-level** - works for text, images, audio, video, ANY data! Perfect foundation for multimodal AI.

## Service Endpoints (When I Need Them)

- **MLflow**: http://<gpu-host>:30500 (check training metrics)
- **Grafana**: http://<gpu-host>:30301 (system metrics)
- **Ray Dashboard**: http://<gpu-host>:31011 (Ray cluster status)

## My Known Issues & Workarounds

1. **SeaweedFS not working** → Use `/fast` directory instead
2. **MLflow connection timeouts** → Usually still logging, just slow
3. **Image pulls take forever** → Use cached images when possible
4. **CPU requests hit limit** → Delete completed jobs aggressively

## Emergency Cleanup

```bash
# When cluster is overloaded
kubectl delete job --all -n ray-cluster
kubectl delete raycluster --all -n ray-cluster
kubectl get pods -n ray-cluster | grep -v Running | awk '{print $1}' | xargs kubectl delete pod -n ray-cluster

# Check what's using resources
kubectl top pods -A --sort-by=cpu
kubectl describe node ndn-master | grep -A20 "Allocated resources"
```

## Important Environment Settings

```bash
# Always use this for kubectl commands
export KUBECONFIG=~/.kube/k3s-workstation-config

# Or set directly in commands:
kubectl --kubeconfig=~/.kube/k3s-workstation-config get nodes
```

## Kubernetes Cluster Access

- **Cluster**: k3s on Linux workstation (<gpu-host>)
- **Config File**: `~/.kube/k3s-workstation-config`
- **Node Name**: `ndn-master` (Ready, control-plane/master)
- **GPUs**: 2x NVIDIA GPUs (RTX 4070 Ti + RTX 3090)
- **Available Namespaces**:
  - `ray-cluster` - For Ray distributed training
  - `mlflow` - MLflow tracking server
  - `aim-tracking` - Aim experiment tracking
  - `seaweedfs` - S3-compatible storage
  - `monitoring` - Prometheus/Grafana
  - `builds` - Kaniko build system
  - `kuberay-system` - KubeRay operator

## Project Overview

This project implements a state-of-the-art diffusion-based language model combining:
- **Mercury**: Ultra-fast parallel token generation (1000+ tokens/sec)
- **SEDD**: Score entropy loss for GPT-2 level quality
- **Ray**: Distributed training across Mac M2 + Linux GPU workstation

Expected outcome: 25-75% perplexity reduction with 100-500+ tokens/sec generation speed.

## GPU Training Best Practices

### Critical GPU Requirements

1. **ALWAYS include `runtimeClassName: nvidia`** in pod specs for GPU access
   ```yaml
   spec:
     template:
       spec:
         runtimeClassName: nvidia  # CRITICAL: Without this, GPU won't be detected
   ```

2. **Use GPU-enabled base images**:
   - For Ray: `rayproject/ray:2.47.1-py311-gpu`
   - For PyTorch: `nvcr.io/nvidia/pytorch:23.10-py3` (requires auth)
   - Alternative: `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`

3. **Set NVIDIA environment variables**:
   ```yaml
   env:
   - name: CUDA_VISIBLE_DEVICES
     value: "0" or "1"  # RTX 4070 Ti (0) or RTX 3090 (1)
   - name: NVIDIA_VISIBLE_DEVICES
     value: all
   - name: NVIDIA_DRIVER_CAPABILITIES
     value: compute,utility
   ```

### Resource Allocation

- **RTX 4070 Ti** (GPU 0): 12GB VRAM, good for models up to ~800M params
- **RTX 3090** (GPU 1): 24GB VRAM, good for models up to ~1.6B params
- **CPU Resources**: 16 cores total, be conservative with requests (1-2 cores)
- **Memory**: Request 12-16Gi, limit 24-32Gi for GPU workloads

### Working Deployment Patterns

1. **Direct Kubernetes Jobs** (Simple, reliable):
   ```yaml
   apiVersion: batch/v1
   kind: Job
   spec:
     template:
       spec:
         runtimeClassName: nvidia
         nodeSelector:
           kubernetes.io/hostname: ndn-master
         containers:
         - resources:
             requests:
               nvidia.com/gpu: 1
               cpu: "1"
               memory: "12Gi"
   ```

2. **RayJob with Autoscaling** (For distributed training):
   - Use separate head (CPU) and worker (GPU) groups
   - Head node doesn't need GPU or nvidia runtime
   - Worker nodes MUST have `runtimeClassName: nvidia`

### Common Issues and Solutions

1. **GPU Not Detected**:
   - Missing `runtimeClassName: nvidia` (most common)
   - Wrong base image (use GPU-enabled variants)
   - Missing NVIDIA environment variables

2. **Resource Scheduling Failures**:
   - CPU requests too high (>15 cores total)
   - Check with: `kubectl describe node ndn-master | grep -A20 "Allocated resources"`
   - Clean up: Delete unused Ray clusters and jobs

3. **Slow Image Pulls**:
   - PyTorch images are 3-7GB
   - Consider using cached images or building custom images
   - Pull-through cache configured at `k3s-registry.kube-system.svc.cluster.local:5000`

### Training Script Best Practices

- Always include MLflow metrics for LLM evaluation (perplexity, loss, etc)
- Add tags for data type (synthetic/real), model architecture, training stage
- Implement early stopping to avoid wasting GPU time
- Use mixed precision training (`torch.cuda.amp`) to fit larger models
- Check GPU availability early: `torch.cuda.is_available()`

### Data Requirements

**Current Status**: Using synthetic structured data leads to high loss (6.7-8.4)
- Synthetic data creates artificial patterns that don't represent real language
- Real data is essential for meaningful language model training

**Recommended Datasets**:
1. **OpenWebText** (~40GB) - Open-source recreation of GPT-2's training data
2. **WikiText-103** (~500MB) - High-quality Wikipedia articles
3. **The Pile** (~825GB) - Diverse text from multiple sources
4. **C4** (Colossal Clean Crawled Corpus) - Google's cleaned web crawl
5. **RedPajama** - Open reproduction of LLaMA training data
6. **mC4** - Multilingual C4 (100+ languages) - Use with streaming!

**Data Loading Strategy**:
- Use HuggingFace `datasets` library for easy access
- **CRITICAL**: Use `streaming=True` for large datasets like mC4
- Without streaming, mC4 can take 25+ hours to download!
- Consider data sharding for distributed training
- Pre-tokenize data for faster training

### Stage 2 Real Data Implementation

**Key Findings**:
1. **Tokenizer Choice**: ByT5 (byte-level) is best for multilingual/multimodal
   - Only 384 tokens (3 special + 256 bytes + 125 extra_id)
   - Works with ANY language without vocabulary limitations
   - Perfect for future multimodal extensions (images/audio as bytes)

2. **Streaming is Essential**:
   ```python
   dataset = load_dataset("mc4", "en", split="train", streaming=True)
   ```
   - Avoids 25+ hour downloads for multilingual datasets
   - Start training immediately with minimal buffering
   - Use `interleave_datasets()` for balanced multilingual training

3. **Working Stage 2 Configs**:
   - `stage2-real-data-fixed.yaml` - GPT-2 tokenizer + WikiText-103
   - `stage2-multilingual.yaml` - XLM-RoBERTa for 100 languages
   - `stage2-byt5-streaming.yaml` - ByT5 + mC4 streaming (RECOMMENDED)

### /fast Directory Usage

The `/fast` directory is a high-speed local storage mount available on the node:
- **Path**: `/fast` (hostPath volume)
- **Storage**: 8.2TB total (shows as nvme0n1p3, not nvme1n1)
- **Available**: 1.3TB free space (72% used)
- **Purpose**: Cache datasets, checkpoints, and intermediate results
- **Persistence**: Data persists across pod restarts
- **Usage in pods**:
  ```yaml
  volumeMounts:
  - mountPath: /fast
    name: fast-cache
  volumes:
  - name: fast-cache
    hostPath:
      path: /fast
      type: Directory
  ```

**Best Practices**:
- Download datasets to `/fast/huggingface` for caching
- Save checkpoints to `/fast/checkpoints`
- Use `/fast/pip-cache` for pip packages
- Monitor disk usage: `df -h /fast`
- Note: Already cached 38GB of mC4 data for reuse

### SeaweedFS Issues (TODO)

SeaweedFS is deployed but not working as a filesystem provider:
- **Service**: Running in `seaweedfs` namespace
- **S3 Endpoint**: http://<gpu-host>:30333
- **Issue**: Not mounting properly as filesystem
- **Workaround**: Use `/fast` directory for now
- **Investigation needed**: Check CSI driver configuration

### Successful Training Examples

1. **Titans Memory with ByteDance PMA**: 168M params, GPU-accelerated, 65x speedup achieved
   - Fixed GPU detection with `runtimeClassName: nvidia`
   - 100% memory utilization (fixed from 0%)
   - Early stopping at optimal loss (6.73)
   - See: `docs/TRAINING_FINDINGS.md`

2. **TTRL Implementation**: 1B tokens with surprise-based memory
3. **Distributed Training**: Ray autoscaling with GPU workers

### Documentation

- **Training Findings**: `docs/TRAINING_FINDINGS.md` - Latest results and learnings
- **Real Data Guide**: `docs/REAL_DATA_IMPLEMENTATION.md` - How to use real datasets
- **Docker Strategy**: `docs/DOCKER_STRATEGY.md` - Image management approach

### Debugging Commands

```bash
# Check GPU allocation
kubectl describe node ndn-master | grep -A5 nvidia

# Check pod GPU access
kubectl exec POD_NAME -- python -c "import torch; print(torch.cuda.is_available())"

# Monitor GPU usage
kubectl exec POD_NAME -- nvidia-smi

# Check resource usage
kubectl top nodes
kubectl top pods -A
```

## 📚 Implemented Components Inventory

### Core Models

#### SEDD (Score Entropy Discrete Diffusion)
- **SEDDModel**: Main model with HuggingFace integration (`src/models/sedd_model.py`)
- **RefactoredSEDDModel**: Improved modular version (`src/models/refactored_sedd.py`)
- **SEDDNeuroSymbolicModel**: Symbolic reasoning integration (`src/models/sedd_neurosymbolic_integration.py`)
- **SmolLMSEDD**: Brain transplant from SmolLM (`models/smollm_sedd.py`)
- **SmolLM3SEDDModel**: SmolLM3 integration (`src/models/smollm3_sedd.py`)

#### Mercury (Parallel Generation)
- **MercuryModel**: Base parallel generation model (`src/models/mercury.py`)
- **MercuryTransformer**: Transformer implementation (`src/models/transformer.py`)
- **MercuryParallelDecoder**: Parallel decoding architecture (`src/models/mercury_parallel_generation.py`)
- **OptimizedMercuryGenerator**: Production-optimized version (`src/models/mercury_optimized.py`)

#### Memory Systems
- **TitansMemoryBank**: Surprise-based memory with chunking (`scripts/titans_memory.py`)
- **AdaptiveTitansModel**: GPU-adaptive version (`scripts/heterogeneous_gpu_worker.py`)
- **HierarchicalTitansMemory**: Multi-level memory hierarchy (`src/models/mnemosyne_memory_integrated.py`)
- **MnemosyneModel**: Advanced memory-augmented architecture (`src/models/mnemosyne_model.py`)
- **MnemosyneWithDiffusion**: Diffusion-integrated memory model (`src/models/mnemosyne_model.py`)

### Training Components

#### Schedulers & Optimizers
- **AdaptiveTrainingScheduler**: Dynamic LR based on perplexity (`scripts/train_adaptive.py`)
- **AdaptiveStepSizeScheduler**: Diffusion step size adaptation (`scripts/train_adaptive.py`)
- **MnemosyneTrainingSchedule**: Memory-aware training schedule (`src/training/mnemosyne_training_schedule.py`)
- **TemperatureScheduler**: Adaptive temperature scheduling (`src/training/temperature_scheduler.py`)

#### Training Infrastructure
- **SEDDTrainer**: Base trainer with MLflow integration (`src/training/trainer.py`)
- **CompleteSEDDTrainer**: Full-featured training pipeline (`scripts/train_sedd_complete.py`)
- **HybridTitansTrainer**: Multi-architecture training (`scripts/hybrid_titans_training.py`)
- **SEDDDistributedTrainer**: Distributed training support (`infrastructure/distributed_training_setup.py`)

### Advanced Features

#### Sampling & Generation
- **SEDDSampler**: Advanced sampling strategies (`src/models/sedd_sampling.py`)
- **SEDDTextGenerator**: Text generation interface (`src/generation/text_generation.py`)
- **ConversationGenerator**: Multi-turn dialogue support (`src/generation/text_generation.py`)
- **Progressive Token Sampling**: Adaptive quality sampling (tests show implementation)

#### Loss Functions
- **DiffusionWeightedScoreEntropyLoss**: SEDD score entropy loss (`src/models/sedd_losses.py`)
- **Enhanced loss implementations**: Various specialized losses (`tests/test_enhanced_sedd.py`)

#### Noise Schedules
- **SEDDNoiseSchedule**: Base noise scheduling (`src/models/refactored_sedd.py`)
- **Cosine Beta Schedule**: Smooth noise scheduling (implemented in multiple models)
- **Adaptive schedules**: Based on content difficulty (partial implementation)

### Integration Components

#### MLflow & Tracking
- **SEDDMLflowTracker**: Comprehensive metrics tracking (`src/training/sedd_mlflow_metrics.py`)
- **MnemosyneMLflowTracker**: Memory-aware tracking (`src/tracking/mlflow_enhanced.py`)
- **SEDDMetrics**: LLM-specific metrics collection (`src/training/sedd_mlflow_metrics.py`)

#### Multi-Model Integration
- **ARToDiffusionAdapter**: Autoregressive to diffusion adapter (`src/models/ar_to_diffusion_adapter.py`)
- **AdvancedPWACoordinator**: Progressive Weight Averaging (`scripts/advanced_pwa_coordinator.py`)

### Testing & Validation
- **SEDDValidator**: Model validation framework (`scripts/validate_sedd.py`)
- **SEDDTestFixtures**: Comprehensive test utilities (`tests/fixtures/sedd_fixtures.py`)
- **MnemosyneBenchmarkSuite**: Performance benchmarking (`src/evaluation/benchmark_suite.py`)

### Configuration Management
- **SEDDConfig**: Model configuration (`src/config/training_config.py`)
- **DiffusionConfig**: Diffusion-specific settings (`src/config/training_config.py`)
- **MnemosyneConfig**: Memory system configuration (`src/models/mnemosyne_model.py`)
- **TitansMemoryConfig**: Titans-specific configuration (`scripts/titans_memory.py`)

## 🚧 Components from TIM Design (Not Yet Implemented)

### From TIM-Inspired Innovations (`docs/design/TIM_DIFFUSION_INNOVATIONS.md`):
1. **Hierarchical Diffusion**: Multi-level abstraction generation
2. **Selective Denoising**: Intelligent noise reduction based on relevance
3. **Infinite Generation**: Unlimited sequence length with pruning
4. **Parallel Branches**: Independent generation paths

### From Synthesis Document (`docs/design/TIM_DISTILLATION_SYNTHESIS.md`):
1. **HierarchicalDistillationSEDD**: Layer-wise knowledge distillation
2. **SelectiveDistillationDenoiser**: Focus compute on important regions
3. **InfiniteCurriculumDistillation**: Adaptive curriculum generation
4. **ParallelMultiTeacherDistillation**: Multi-teacher knowledge transfer

## 🎯 Current Focus (2-Week Sprint)

**Day 1-2**: ✅ SmolLM-SEDD wrapper created and tested
**Day 3-4**: 🔄 Implement basic diffusion loop with adaptive scheduling
**Next**: Use existing `AdaptiveStepSizeScheduler` instead of simple cosine schedule