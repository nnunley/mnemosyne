# Mercury-SEDD Integration Plan

## Executive Summary

We're combining Mercury's ultra-fast parallel generation (1000+ tokens/sec) with SEDD's state-of-the-art discrete diffusion techniques. This integration will maintain Mercury's speed while achieving GPT-2 level quality through better training and sampling methods.

**Expected Outcome**: 25-75% perplexity reduction while maintaining current generation speed.

## Technical Overview

### What We're Building
1. **SEDD Transition Matrices**: Replace continuous noise schedules with discrete-specific matrices
2. **Score Entropy Loss**: New training objective that models probability ratios
3. **Tweedie Sampling**: Optimal denoising using learned ratios
4. **Arbitrary Infilling**: Generate text from any position without special training

### Why It Works
- Mercury provides the fast parallel architecture
- SEDD provides optimal discrete diffusion methods
- Combined: Fast generation with high quality

## Development Phases

### Phase 1: Transition Matrices (Week 1, 2-3 days)
**Goal**: Implement discrete-specific diffusion schedules

**Tasks**:
```python
# Add to NoiseSchedule class:
- Q_uniform matrix (fully connected graph)
- Q_absorb matrix (MASK absorbing state)  
- Efficient exp(σ(t)Q) computation
- Forward transition probabilities p(x_t|x_0)
```

**Deliverable**: Updated `diffusion.py` with new schedule options

### Phase 2: Score Entropy Loss (Week 2, 4-5 days)
**Goal**: Implement SEDD's core innovation

**Tasks**:
```python
# New loss function:
- ScoreEntropyLoss class
- Denoising score entropy (Eq. 10 from SEDD)
- Model outputs log p(y)/p(x) ratios
- Update training loop
```

**Deliverable**: New `losses.py` module and updated trainer

### Phase 3: Tweedie Sampling (Week 3, 2-3 days)
**Goal**: Optimal sampling using discrete Tweedie theorem

**Tasks**:
```python
# Enhanced sampling:
- Discrete Tweedie denoising formula
- τ-leaping strategy implementation
- Sampling comparison tools
```

**Deliverable**: Updated `MercuryModel.sample()` with new strategy

### Phase 4: Advanced Features (Week 4, 2-3 days)
**Goal**: Enable flexible generation patterns

**Tasks**:
```python
# Infilling support:
- Conditional generation via Bayes rule
- Arbitrary position masking
- Middle-out generation examples
```

**Deliverable**: New generation methods in `mercury.py`

## Implementation Notes

### Key Technical Details

1. **Matrix Computation**:
   ```python
   # Efficient computation avoiding full matrix storage
   def compute_transition(self, t, x):
       # For Q_uniform: closed form solution
       # For Q_absorb: sparse matrix operations
       return exp_Qt_column
   ```

2. **Score Entropy Formula**:
   ```python
   # Core loss computation
   loss = sum_y w_xy * (s_θ(x)_y - p(y|x0)/p(x|x0) * log(s_θ(x)_y))
   # Where K(a) = a(log(a) - 1) ensures loss >= 0
   ```

3. **Model Architecture Change**:
   ```python
   # Old: outputs clean token predictions
   # New: outputs log probability ratios
   output_shape = (batch, seq_len, vocab_size)  # ratios to other tokens
   ```

### Success Metrics

1. **Perplexity**: Target 25-75% reduction vs baseline
2. **Speed**: Maintain 1000+ tokens/sec on H100
3. **Quality**: MAUVE score > 0.95 for conditional generation
4. **Memory**: < 10% increase in memory usage

### Testing Strategy

1. **Unit Tests**: Each new component isolated
2. **Integration Tests**: End-to-end generation
3. **Benchmarks**: Speed and quality metrics
4. **A/B Testing**: Compare with current implementation

## Risk Management

### Potential Issues & Solutions

1. **Training Instability**
   - Solution: Gradient clipping, learning rate tuning
   - Fallback: Feature flags to disable new loss

2. **Memory Overhead**
   - Solution: Sparse matrix operations, caching
   - Fallback: Reduce batch size if needed

3. **Compatibility**
   - Solution: Keep old methods as options
   - Fallback: Version pinning for dependencies

### Rollback Plan
- All changes behind feature flags
- Git tags at each phase completion
- Comprehensive logging for debugging

## Quick Start Commands

```bash
# Phase 1 - Test transition matrices
python -m pytest tests/test_diffusion.py::test_transition_matrices

# Phase 2 - Train with score entropy
python train.py --loss=score_entropy --schedule=absorb

# Phase 3 - Compare sampling strategies  
python evaluate.py --sampling=tweedie --baseline=current

# Phase 4 - Test infilling
python generate.py --mode=infill --mask="[MASK] is the capital of France"
```

## References
- Mercury Paper: `docs/Mercury_Ultra-Fast_Language_Models_Based_on_Diffusion.pdf`
- SEDD Paper: `docs/Discrete_Diffusion_Modeling_by_Estimating_the_Ratios_of_the_Data_Distribution.pdf`
- SEDD Code: https://github.com/louaaron/Score-Entropy-Discrete-Diffusion