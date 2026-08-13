# Key Concepts: Diffusion Models, Mercury, and SEDD

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Diffusion Models for Language

### What are Diffusion Models?

Diffusion models generate data by learning to reverse a gradual noising process:
1. **Forward Process**: Add noise to clean data over T timesteps
2. **Reverse Process**: Learn to remove noise, generating clean data from random noise

For language, this means:
- Start with a sentence: "The cat sat on the mat"
- Gradually corrupt it: "The [MASK] sat [MASK] the [MASK]"
- Learn to reverse: Generate coherent text from corrupted versions

### Discrete vs Continuous Diffusion

**Continuous** (images):
- Add Gaussian noise to pixel values
- Use score matching to learn gradients

**Discrete** (text):
- Replace tokens with other tokens or MASK
- Use transition matrices to model changes
- Requires special techniques (hence SEDD)

## Mercury: Ultra-Fast Parallel Generation

### Core Innovation: Parallel Token Generation

Traditional autoregressive models generate one token at a time:
```
The -> The cat -> The cat sat -> The cat sat on -> ...
```

Mercury generates multiple tokens in parallel:
```
[MASK] [MASK] [MASK] [MASK] -> The [MASK] sat [MASK] -> The cat sat on
```

### Key Techniques

1. **Coarse-to-Fine Refinement**
   - Start with rough predictions
   - Iteratively improve all positions
   - Converge to high-quality text

2. **Transformer Architecture**
   - Compatible with existing optimizations
   - Efficient attention mechanisms
   - Time conditioning for diffusion steps

3. **Speed Achievements**
   - 1000+ tokens/sec on H100 GPUs
   - 10x faster than autoregressive models
   - Maintains comparable quality

## SEDD: Score Entropy Discrete Diffusion

### The Problem with Discrete Diffusion

Standard diffusion techniques don't work well for discrete data:
- Can't compute gradients of discrete tokens
- Probability ratios can be unstable
- Traditional losses perform poorly

### SEDD's Solution: Score Entropy

Instead of predicting clean data directly, SEDD models **probability ratios**:
```
s_θ(x, t) ≈ p_t(y) / p_t(x)
```

This tells us: "How much more likely is token y than token x at time t?"

### Key Components

1. **Score Entropy Loss**
   ```
   L_SE = E[∑_y w_xy * (s_θ(x)_y - p(y)/p(x) * log(s_θ(x)_y) + K(p(y)/p(x)))]
   ```
   - Handles positive ratios naturally
   - More stable than alternatives
   - Enables likelihood evaluation

2. **Transition Matrices**
   - **Q_uniform**: Any token can become any other token
   - **Q_absorb**: Tokens can become MASK (absorbing state)
   ```
   Q_uniform[i,j] = 1/(N-1) if i≠j else -1
   Q_absorb[i,j] = -1 if i=j<N else 1 if j=N else 0
   ```

3. **Discrete Tweedie's Theorem**
   - Optimal denoising formula for discrete data
   - Uses learned ratios for better quality
   - Enables fewer sampling steps

### Why Score Entropy Works

1. **Positive Constraint**: Ratios must be positive (built into loss)
2. **Efficiency**: Only model ratios between nearby tokens
3. **Flexibility**: Works with any discrete structure
4. **Quality**: Beats GPT-2 on perplexity benchmarks

## How Mercury and SEDD Work Together

### Complementary Strengths

- **Mercury**: Provides the fast parallel architecture
- **SEDD**: Provides the optimal training method
- **Together**: Fast generation with state-of-the-art quality

### Integration Points

1. **Model Architecture**
   - Mercury's transformer outputs SEDD's log ratios
   - Time conditioning supports both approaches
   - Parallel generation uses SEDD's sampling

2. **Training Process**
   - Use SEDD's score entropy loss
   - Mercury's architecture for efficiency
   - Distributed training with Ray

3. **Sampling Strategy**
   - SEDD's Tweedie denoising
   - Mercury's parallel updates
   - Optimal quality/speed trade-off

## Practical Implications

### For Training
- More stable than standard diffusion
- Better perplexity with same compute
- Easier to debug and monitor

### For Inference
- 10x+ faster generation
- Flexible prompting (any position)
- Quality/speed trade-off control

### For Applications
- Real-time code completion
- Interactive text generation
- Efficient batch processing

## Key Formulas Reference

### Score Entropy Loss
```
L_DSE = E[∑_y w_xy * (s_θ(x)_y - p(y|x_0)/p(x|x_0) * log(s_θ(x)_y))]
```

### Tweedie Denoising
```
p_0|t(x_0|x_t) = exp(-tQ)[p_t(i)/p_t(x_t)] * exp(tQ)(x_t, x_0)
```

### Forward Transition
```
p(x_t|x_0) = [exp(σ(t)Q)]_{x_0,x_t}
```

These concepts form the theoretical foundation for achieving both speed and quality in discrete diffusion models.