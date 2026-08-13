# Research Papers Summary

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Overview

This project builds on two groundbreaking papers that together enable ultra-fast, high-quality language generation through diffusion models.

## Paper 1: Mercury - Ultra-Fast Language Models Based on Diffusion

**Authors**: Inception Labs Team
**Key Innovation**: Parallel token generation achieving 1000+ tokens/sec

### Main Contributions

1. **Parallel Generation Architecture**
   - Unlike autoregressive models that generate one token at a time
   - Generates multiple tokens simultaneously in a coarse-to-fine manner
   - Achieves 10x speedup over traditional models

2. **Performance Benchmarks**
   - Mercury Coder Mini: 1109 tokens/sec on H100 GPU
   - Mercury Coder Small: 737 tokens/sec on H100 GPU
   - Maintains quality comparable to GPT-4o Mini and Claude 3.5 Haiku

3. **Practical Applications**
   - Optimized for coding tasks
   - Ranked #2 on Copilot Arena for quality
   - #1 for generation speed

### Technical Details

- **Architecture**: Transformer-based with time conditioning
- **Training**: Standard diffusion objective on trillions of tokens
- **Inference**: Custom engine with dynamic batching
- **Context**: Supports up to 32k tokens (128k with extensions)

## Paper 2: SEDD - Discrete Diffusion Modeling by Estimating Ratios

**Authors**: Aaron Lou, Chenlin Meng, Stefano Ermon (Stanford)
**Key Innovation**: Score entropy loss for discrete diffusion

### Main Contributions

1. **Score Entropy Loss**
   - Novel loss function specifically for discrete data
   - Models probability ratios p_t(y)/p_t(x) instead of raw probabilities
   - 25-75% perplexity reduction vs existing diffusion models

2. **Theoretical Advances**
   - Discrete Tweedie's theorem for optimal denoising
   - Principled transition matrices (Q_uniform, Q_absorb)
   - Enables likelihood-based evaluation

3. **Empirical Results**
   - Beats GPT-2 on zero-shot perplexity tasks
   - 6-8x better generative perplexity than unannealed GPT-2
   - Enables arbitrary position infilling without special training

### Technical Framework

**Score Entropy Formula**:
```
L_SE = E[∑_y w_xy * (s_θ(x)_y - p(y)/p(x) * log(s_θ(x)_y) + K(p(y)/p(x)))]
```

**Key Properties**:
- Ensures positive probability ratios
- More stable training than alternatives
- Computationally tractable

## Synergy: Mercury + SEDD

### Combined Advantages

1. **Speed from Mercury**
   - Parallel token generation
   - Optimized inference engine
   - Hardware-aware implementation

2. **Quality from SEDD**
   - Superior training objective
   - Optimal sampling strategy
   - Theoretical guarantees

3. **Result**: State-of-the-art quality at unprecedented speed

### Implementation Strategy

1. **Architecture**: Use Mercury's parallel transformer
2. **Training**: Apply SEDD's score entropy loss
3. **Sampling**: Implement discrete Tweedie denoising
4. **Optimization**: Distributed training with Ray

## Key Differences from Prior Work

### vs Autoregressive Models (GPT, Claude)
- **Speed**: 10x+ faster generation
- **Flexibility**: Can infill from any position
- **Trade-offs**: Can balance speed/quality dynamically

### vs Continuous Diffusion (Imagen, DALL-E)
- **Domain**: Designed for discrete tokens, not continuous values
- **Theory**: Uses transition matrices, not Gaussian noise
- **Loss**: Score entropy instead of score matching

### vs Previous Discrete Diffusion (D3PM, BERT-Diffusion)
- **Performance**: 25-75% better perplexity
- **Speed**: Orders of magnitude faster
- **Stability**: More robust training

## Practical Implications

### For Development
- Train on standard hardware with Ray
- Use existing transformer optimizations
- Monitor with standard metrics

### For Deployment
- Real-time generation possible
- Flexible API (compatible with OpenAI)
- Scalable with Ray Serve

### For Research
- Opens new directions in discrete diffusion
- Theoretical framework for future work
- Benchmark for speed/quality trade-offs

## Critical Formulas

### Mercury's Diffusion Process
```
x_t = sqrt(α_t) * x_0 + sqrt(1 - α_t) * ε
```

### SEDD's Score Entropy
```
L_DSE = E[∑_y Q_t(x,y) * (s_θ(x,t)_y - p_t|0(y|x_0)/p_t|0(x|x_0) * log(s_θ(x,t)_y))]
```

### Discrete Tweedie Denoising
```
P(x_i^{t-Δt} | x_t) = exp(-σ_Δt * Q) * s_θ(x_t)_i * exp(σ_Δt * Q)(x_i^t, x_i^{t-Δt})
```

## Resources

- Mercury API: platform.inceptionlabs.ai
- SEDD Code: github.com/louaaron/Score-Entropy-Discrete-Diffusion
- This Implementation: Combines both approaches with Ray for distributed training