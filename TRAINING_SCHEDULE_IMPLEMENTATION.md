# Training Schedule Implementation

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Overview

We've implemented two proven training schedules from industry leaders:

1. **SmolLM3 Multi-Stage Training** - HuggingFace's 3-stage progressive approach
2. **ByteDance Model Merging** - Constant learning rate periods with checkpoint averaging

## SmolLM3 Training Schedule

### Stage 1: Foundation (100B tokens)
- **Duration**: ~40 hours on 2x GPU
- **Data Mix**: 85% Web, 12% Code, 3% Math
- **Context Length**: 2048 tokens
- **Learning Rate**: 5e-4 with 2000 step warmup
- **Focus**: Establish basic language understanding

### Stage 2: Refinement (50B tokens)
- **Duration**: ~20 hours on 2x GPU
- **Data Mix**: 75% Web, 15% Code, 10% Math
- **Context Length**: 4096 tokens (2x extension)
- **Learning Rate**: 4e-4
- **Focus**: Improve quality with better data

### Stage 3: Specialization (20B tokens)
- **Duration**: ~8 hours on 2x GPU
- **Data Mix**: 63% Web, 24% Code, 13% Math/Reasoning
- **Context Length**: 8192 tokens (2x extension)
- **Learning Rate**: 1e-4
- **Focus**: Task-specific capabilities

### Key Features
- **Progressive Context Extension**: 2K → 4K → 8K tokens
- **Data Quality Progression**: General → High-quality → Specialized
- **Grouped Query Attention (GQA)**: Memory-efficient attention mechanism
- **Intra-Document Masking**: Prevents information leakage

## ByteDance Model Merging Schedule

### Constant Learning Rate Periods
1. **Period 1**: Steps 10K-20K at 5e-4
2. **Period 2**: Steps 30K-40K at 4e-4
3. **Period 3**: Steps 50K-60K at 3e-4

### Merging Points
1. **Step 20K**: Merge checkpoints 50/50
2. **Step 40K**: Merge checkpoints 60/40 (favor recent)
3. **Step 60K**: Merge checkpoints 70/30 (strong favor recent)

### Benefits
- **40-60% faster convergence** compared to standard training
- **Automatic recovery** from training instabilities
- **EMA (Exponential Moving Average)** for smooth progress

## Implementation Details

### Configuration Templates
```bash
# Basic template
configs/stage1_minimal.yaml.j2

# SmolLM3 + ByteDance schedule (RECOMMENDED)
configs/stage1_smollm_schedule.yaml.j2
```

### Deployment Scripts
```bash
# Deploy with SmolLM3 schedule
./scripts/deploy_smollm_schedule.sh

# Deploy with basic template
./scripts/deploy_stage1_templated.sh
```

### Training Command
```bash
# Local testing
python train.py --mode=local --config=configs/stage1_smollm_schedule.yaml.j2 --environment=development

# Production cluster
python train.py --mode=ray --config=configs/stage1_smollm_schedule.yaml.j2 --environment=cluster
```

## Data Sources

### SmolLM3 Datasets (All from HuggingFace)
- **Web**: FineWeb-Edu, FineWeb2, DCLM, CulturaX
- **Code**: The Stack v2, StarCoderData, Stack-Edu
- **Math**: FineMath, FineWebMath, MegaMath
- **Reasoning**: OpenMathInstruct, OpenThoughts, Llama-Nemotron

### Custom Additions
- **Exercism**: Our curated programming exercises
- **Synthetic Diffusion**: Generated examples for SEDD
- **Curated Examples**: Hand-picked high-quality samples

## Expected Results

### Performance Targets
- **Perplexity**: 25-75% reduction vs baseline
- **Speed**: 100+ tokens/sec (M2), 500+ tokens/sec (2xGPU)
- **Training Time**: ~68 hours total (40+20+8)
- **Memory Usage**: 25% reduction with GQA

### Quality Milestones
- **Stage 1 End**: Basic language modeling achieved
- **Stage 2 End**: Improved coherence and factuality
- **Stage 3 End**: Strong task-specific performance

## Monitoring

### Metrics to Track
1. **Per-Stage Metrics**: Loss, perplexity, validation scores
2. **Merging Events**: Checkpoint quality before/after merge
3. **Context Extension**: Performance at different lengths
4. **Data Mix Impact**: Quality by data source

### Dashboards
- **MLflow**: http://<gpu-host>:30500
- **Ray**: http://<gpu-host>:31011
- **Grafana**: http://<gpu-host>:30301

## Why These Schedules?

### SmolLM3 Benefits
- **Proven at scale**: Used for production models
- **Efficient training**: Progressive difficulty reduces waste
- **Quality results**: Consistently strong benchmarks

### ByteDance Benefits
- **Cost reduction**: 40-60% fewer training steps
- **Stability**: Automatic recovery from spikes
- **Flexibility**: Works with any model architecture

## Next Steps

1. **Deploy Stage 1**: Use `deploy_smollm_schedule.sh`
2. **Monitor Progress**: Watch stage transitions carefully
3. **Checkpoint Management**: Save all merge points
4. **Evaluation**: Run benchmarks after each stage

This implementation gives us the best of both worlds: SmolLM3's proven data curriculum with ByteDance's efficient training dynamics.