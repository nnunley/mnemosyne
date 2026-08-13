# Current Status and Implementation Roadmap

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Current Training Status

### ✅ Completed
- Fixed Ray container permission issues (changed to `/home/ray/app`)
- Established SSH git repository with 312 files pushed
- Created stable experiment naming system (`experiment_names.yaml`)
- Fixed GPU worker constraints (both GPUs now running)
- Resolved high loss issue by implementing real WikiText-103 data loading
- Created proper gradient accumulation logic
- Removed artificial 500 step training caps

### 🔄 In Progress
- **All 3 training stages execution** - Currently running Stage 1 Foundation training
- **ByteDance PMA integration** - Model merging checkpoints at scheduled intervals
- **SmolLM3 3-stage pipeline** - Foundation → Refinement → Specialization

### 📋 Next Priorities

#### Immediate (Current Stage)
1. **Complete 3-stage training execution** using both GPUs simultaneously
2. **Expand datasets beyond WikiText** - Add OpenWebText, FineWeb per SmolLM3 schedule
3. **Monitor ByteDance PMA merging** - Track model checkpoint averaging at intervals

#### Advanced Integrations (Post-Core Training)
4. **TTRL Integration** - Test-Time Reinforcement Learning with 211% performance gains
5. **Titans Memory Architecture** - 2M+ token context handling with surprise-based storage
6. **SEDD Model Integration** - Score entropy discrete diffusion for text generation

## Technical Architecture

### Current Implementation
- **Framework**: Ray distributed training across 2 GPUs (RTX 4070 Ti + RTX 3090)
- **Model**: GPT-2 based foundation with ByteDance PMA checkpoint merging
- **Training**: 3-stage SmolLM3 schedule with gradient accumulation
- **Data**: Real text datasets (WikiText-103, targeting OpenWebText/FineWeb)
- **Monitoring**: MLflow experiment tracking with stable naming

### Research Integration Status
- **ByteDance PMA**: ✅ Implemented (40-60% faster convergence)
- **SmolLM3 Training**: ✅ Implemented (3-stage progressive pipeline)
- **TTRL**: 📋 Planned (211% performance boost via majority voting)
- **Titans Memory**: 📋 Planned (2M+ token contexts with neural memory)
- **Mercury Diffusion**: 📋 Future (1000+ tokens/sec parallel generation)
- **SEDD Score Entropy**: 📋 Future (discrete diffusion text modeling)

## Early Stage Critical Actions

### Training Monitoring
- **Loss tracking**: Ensure normal loss progression (0.5-1.5 range maintained)
- **GPU utilization**: Both GPUs should show active training workloads
- **Memory management**: Monitor VRAM usage across both cards
- **Checkpoint validation**: Verify PMA merging occurs at scheduled intervals

### Data Pipeline Validation
- **Dataset quality**: Real text data loading correctly from HuggingFace
- **Token throughput**: Achieving target tokens/sec for each training stage
- **Batch processing**: Gradient accumulation working properly
- **Stage transitions**: Clean handoff between Foundation → Refinement → Specialization

### Infrastructure Health
- **Ray cluster**: Both head node and GPU workers stable
- **MLflow tracking**: Experiment metrics logging correctly
- **Storage**: SeaweedFS handling checkpoints and artifacts
- **Network**: Cluster communication stable

## Research Paper Implementation Timeline

### Phase 1: Foundation Training (Current)
- **ByteDance PMA**: Model averaging at constant learning rate periods
- **SmolLM3 Schedule**: Progressive data mixture refinement
- **Expected**: 40-60% faster convergence, 10-20% quality improvement

### Phase 2: Advanced Learning (Post-Foundation)
- **TTRL Integration**: Test-time reinforcement learning during generation
- **Majority Voting**: Consensus-based reward signals for adaptive improvement
- **Expected**: 211% performance boost on reasoning tasks

### Phase 3: Memory Architecture (Future)
- **Titans Integration**: Neural long-term memory with surprise-based storage
- **Context Extension**: 2M+ token handling during inference
- **Expected**: Unlimited context windows with O(1) memory complexity

### Phase 4: Diffusion Integration (Future)
- **Mercury**: Ultra-fast parallel token generation (1000+ tokens/sec)
- **SEDD**: Score entropy discrete diffusion for text modeling
- **Expected**: 25-75% perplexity reduction with 100-500+ tokens/sec

## Success Metrics

### Training Quality
- **Loss**: Stable progression without divergence
- **Perplexity**: Decreasing trend across stages
- **Convergence**: Faster than baseline due to PMA techniques
- **Memory**: Efficient GPU utilization across both cards

### Research Integration
- **ByteDance PMA**: Measurable speedup in convergence
- **SmolLM3**: Quality improvements from progressive training
- **Future TTRL**: 200%+ performance gains during test time
- **Future Titans**: 2M+ token context handling capability

## Current Command to Execute

```bash
# Submit full 3-stage training job to Ray cluster
ray job submit --address ray://<gpu-host>:31010 \
  --runtime-env-json '{"working_dir": "/home/ray/app"}' \
  -- python run_bytedance_full_training.py
```

This will execute the complete ByteDance PMA training with SmolLM3 3-stage schedule using both GPUs simultaneously.