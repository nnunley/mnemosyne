# Project Overview: Mercury-SEDD Diffusion Model

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Executive Summary

This project implements a state-of-the-art diffusion-based language model that combines:
- **Mercury** (Inception Labs): Ultra-fast parallel token generation achieving 1000+ tokens/sec
- **SEDD** (Stanford): Score entropy loss for discrete diffusion, achieving GPT-2 level quality
- **Ray**: Distributed training across heterogeneous hardware (Mac M2 + Linux GPU workstation)

Expected performance: 25-75% perplexity reduction compared to standard diffusion models while maintaining 100-500+ tokens/sec generation speed.

## Architecture Overview

### Core Components

```
src/
├── models/
│   ├── mercury.py          # Main diffusion model with parallel generation
│   ├── transformer.py      # Transformer backbone with ratio outputs
│   ├── diffusion.py        # Noise schedules and transition matrices
│   └── losses.py           # Score entropy loss implementation
├── training/
│   ├── trainer.py          # Training loop with distributed support
│   └── distributed.py      # Ray Train integration
├── optimization/
│   ├── hyperparams.py      # Hyperparameter optimization framework
│   ├── integration.py      # End-to-end optimization pipeline
│   └── presets/           # Pre-configured optimization strategies
└── config.py              # Centralized configuration management
```

### Key Innovations

1. **Parallel Token Generation** (from Mercury)
   - Generates multiple tokens simultaneously
   - Coarse-to-fine refinement process
   - 10x+ speedup over autoregressive models

2. **Score Entropy Loss** (from SEDD)
   - Models probability ratios p_t(y)/p_t(x)
   - More stable training for discrete diffusion
   - Enables likelihood-based evaluation

3. **Discrete Transition Matrices**
   - Q_uniform: Fully connected transitions
   - Q_absorb: MASK absorbing state
   - Better suited for discrete token spaces

4. **Tweedie Sampling**
   - Optimal denoising using learned ratios
   - 10x fewer sampling steps needed
   - Maintains generation quality

## Design Principles

### 1. Test-Driven Development (TDD)
- All features developed with tests first
- Comprehensive test coverage (unit, integration, property)
- Tests as living documentation

### 2. DRY (Don't Repeat Yourself)
- Centralized configuration (ModelConfig, TrainingConfig)
- Shared test fixtures in conftest.py
- Reusable utilities in utils.py

### 3. Modular Architecture
- Clear separation of concerns
- Easy to extend and modify
- Backward compatibility maintained

### 4. Performance Focus
- Optimized for both speed and quality
- Distributed training support
- Hardware-aware optimizations

## Training Pipeline

### Local Development (Mac M2)
```python
config = ModelConfig.small_config()
model = MercuryModel(config)
trainer = MercuryTrainer(model, training_config)
trainer.train(dataset)
```

### Distributed Training (Ray)
```python
trainer = TorchTrainer(
    train_func,
    scaling_config=ScalingConfig(
        num_workers=2,
        use_gpu=True,
        resources_per_worker={"GPU": 1}
    )
)
results = trainer.fit()
```

## Key Algorithms

### 1. Score Entropy Loss
```
L_DSE = E[∑_y w_xy * (s_θ(x)_y - p(y|x_0)/p(x|x_0) * log(s_θ(x)_y))]
```

### 2. Discrete Tweedie Denoising
```
p_0|t(x_0|x_t) = exp(-tQ)[p_t(i)/p_t(x_t)]
```

### 3. Transition Matrices
- Q_uniform[i,j] = 1/(N-1) if i≠j else -1
- Q_absorb[i,j] = -1 if i=j<N else 1 if j=N else 0

## Performance Targets

- **Perplexity**: 25-75% reduction vs baseline
- **Speed**: 100+ tokens/sec (M2), 500+ tokens/sec (2xGPU)
- **MAUVE Score**: > 0.95 for conditional generation
- **Memory**: < 10% overhead vs standard diffusion

## Development Phases

1. **Phase 0**: Ray infrastructure setup
2. **Phase 1**: Discrete transition matrices
3. **Phase 2**: Score entropy loss implementation
4. **Phase 3**: Tweedie sampling methods
5. **Phase 4**: Arbitrary infilling and scaling

## Hardware Configuration

### Development (Mac M2)
- 8 CPU cores, 16GB RAM
- Head node for Ray cluster
- Light training and testing

### Training (Linux Workstation)
- 16 CPU cores, 2 GPUs, 64GB RAM
- Heavy distributed training
- Multi-GPU experiments

## Future Enhancements

1. **Custom CUDA Kernels**: Further speed optimizations
2. **Larger Models**: Scale to billions of parameters
3. **Multi-Modal Support**: Extend to images and audio
4. **Production Deployment**: Ray Serve integration