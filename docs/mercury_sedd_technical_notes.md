# Mercury-SEDD Technical Notes

## Quick Reference

### Core Concepts Mapping

| Mercury (Current) | SEDD Enhancement | Benefit |
|------------------|------------------|---------|
| Parallel generation | Score entropy training | 25-75% better perplexity |
| Linear/cosine schedules | Q_uniform/Q_absorb matrices | Better for discrete data |
| Cross-entropy loss | Denoising score entropy | Stable discrete diffusion |
| Standard sampling | Tweedie τ-leaping | Optimal denoising |
| Left-to-right only | Arbitrary infilling | Flexible generation |

## Key Implementation Formulas

### 1. Transition Matrices

```python
# Q_uniform - fully connected (all tokens can transition to any other)
Q_uniform[i,j] = 1/(N-1) if i≠j else -1

# Q_absorb - MASK absorbing state (last token is MASK)
Q_absorb[i,j] = -1 if i=j<N else 1 if j=N else 0
```

### 2. Score Entropy Loss


```python
# Denoising Score Entropy (core formula)
L_DSE = E[∑_y w_xy * (s_θ(x)_y - p(y|x_0)/p(x|x_0) * log(s_θ(x)_y))]

# Where:
# s_θ(x)_y = model's predicted log ratio log(p(y)/p(x))
# p(y|x_0)/p(x|x_0) = true ratio from forward process
# w_xy = Q_t(x,y) = transition rate weight
```

### 3. Tweedie Sampling

```python
# Token update probability for x_i at time t-Δt
P(x_i^{t-Δt} | x_t) = exp(-σ_Δt * Q) * s_θ(x_t)_i * exp(σ_Δt * Q)(x_i^t, x_i^{t-Δt})

# Where σ_Δt = σ(t) - σ(t-Δt) is noise difference
```

## Critical Implementation Details

### 1. Efficient Matrix Exponential

```python
# For Q_uniform (closed form):
exp(tQ)_ij = (1 + (N-1)e^(-Nt))/N if i=j else (1 - e^(-Nt))/N

# For Q_absorb (sparse computation):
# Only compute non-zero entries, MASK state is absorbing
```

### 2. Model Output Change

```python
# Current: model predicts clean tokens
logits = model(noisy_tokens, timestep)  # shape: (B, L, V)

# New: model predicts log ratios
log_ratios = model(noisy_tokens, timestep)  # shape: (B, L, V)
# log_ratios[b,i,j] = log(p(token_j at position i) / p(current_token at position i))
```

### 3. Sampling Strategy Comparison

```python
# Current sampling (one token at a time)
for t in reversed(range(T)):
    x = denoise_step(x, t)

# Tweedie τ-leaping (all positions in parallel)
for t in reversed(range(T)):
    for i in range(seq_len):
        x[i] = sample_from_tweedie_distribution(x, t, i)
```

## Practical Tips

### Training Stability
1. Start with small learning rate (1e-4)
2. Use gradient clipping (max_norm=1.0)
3. Warm up score entropy weight from 0.1 to 1.0

### Memory Optimization
1. Use sparse matrices for Q_absorb
2. Cache exp(σQ) computations
3. Checkpoint gradients for long sequences

### Speed Optimization
1. Vectorize ratio computations
2. Use torch.compile for score network
3. Fuse softmax with log operations

## Common Pitfalls

1. **Numerical Instability**: Log of small ratios → use log_softmax tricks
2. **Memory Explosion**: Full V×V ratio matrix → compute only needed entries
3. **Slow Sampling**: Too many denoising steps → use DDIM-style skipping

## Validation Checklist

- [ ] Transition matrices sum to 0 on columns
- [ ] Score entropy loss is non-negative
- [ ] Model outputs valid log ratios (can be negative)
- [ ] Sampling produces valid token indices
- [ ] Generation quality improves with more steps
- [ ] Infilling works without special training

## Quick Experiments

```bash
# 1. Compare schedules
python compare_schedules.py --old=cosine --new=absorb

# 2. Loss ablation
python train.py --loss=cross_entropy --epochs=5
python train.py --loss=score_entropy --epochs=5

# 3. Sampling comparison
python sample.py --method=standard --steps=1000
python sample.py --method=tweedie --steps=100  # 10x fewer!
```

## References in Code

- SEDD Eq. 7 → `ScoreEntropyLoss.forward()`
- SEDD Eq. 19 → `tweedie_tau_leaping()`
- SEDD Alg. 1 → `train_with_score_entropy()`
- Mercury parallel → `MercuryModel.parallel_generate()`
