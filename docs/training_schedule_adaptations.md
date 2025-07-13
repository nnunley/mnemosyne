# Training Schedule Adaptations for Hybrid Diffusion Model

## Overview

Based on the analysis of Mercury, SEDD, and LLaDA, here's an adapted training schedule that incorporates the best practices from all three approaches.

## Revised 5-Week Training Schedule

### Week 0.5: Infrastructure & Architecture Setup
**Goal**: Implement hybrid architecture and verify distributed training

**Tasks**:
1. Build base bidirectional transformer (LLaDA-style)
2. Add time conditioning module (SEDD-style)
3. Implement hierarchical attention (Mercury-inspired)
4. Verify Ray cluster with mixed CPU/GPU nodes
5. Set up monitoring with Aim/MLflow

**Deliverables**:
- Working hybrid model architecture
- Successful multi-node training test
- Monitoring dashboards active

### Week 1: Foundation Training with Masking
**Goal**: Train base model with LLaDA-style masked prediction

**Training Config**:
```python
{
    "loss": "masked_prediction",
    "mask_ratio": "uniform(0, 1)",  # LLaDA approach
    "batch_size": 1280,
    "learning_rate": 4e-4,
    "warmup_steps": 2000,
    "sequence_length": 4096
}
```

**Key Differences from Original Plan**:
- Start with simpler masked prediction before score entropy
- Use LLaDA's proven training recipe
- Focus on bidirectional understanding first

**Checkpoints**:
- 100B tokens: Basic language modeling
- 200B tokens: Evaluate masking patterns
- 300B tokens: First quality assessment

### Week 2: Score Entropy Integration
**Goal**: Transition to SEDD's score entropy loss

**Training Config**:
```python
{
    "loss": "hybrid",
    "loss_weights": {
        "mask_prediction": 0.3,
        "score_entropy": 0.7
    },
    "transition_schedule": "linear",
    "noise_schedule": "cosine",  # SEDD-style
    "batch_size": 1024,  # Slightly reduced for score computation
}
```

**Key Adaptations**:
- Gradual transition from masking to score entropy
- Maintain some mask prediction for stability
- Implement concrete score computation

**Milestones**:
- Implement ratio normalization
- Verify positive score ratios
- Compare perplexity with pure masking

### Week 3: Hierarchical Generation & Tweedie Sampling
**Goal**: Add Mercury's coarse-to-fine structure and SEDD's optimal sampling

**Architecture Updates**:
```python
{
    "coarse_blocks": 8,
    "fine_blocks": 24,
    "generation_strategy": "hierarchical",
    "sampling": {
        "primary": "tweedie",
        "fallback": "ancestral",
        "tau_leaping": true
    }
}
```

**Training Modifications**:
- Separate losses for coarse and fine predictions
- Implement Mercury's weighted denoising
- Add generation quality metrics

**Speed Targets**:
- Coarse generation: 500+ tokens/sec
- Fine generation: 100+ tokens/sec
- Quality trade-off controls implemented

### Week 4: Parallel Optimization & Scaling
**Goal**: Achieve Mercury-level speeds with SEDD quality

**Optimizations**:
```python
{
    "parallel_generation": true,
    "dynamic_batching": true,
    "speed_quality_control": {
        "min_steps": 10,
        "max_steps": 1000,
        "adaptive_threshold": 0.95
    },
    "gradient_accumulation": 8,
    "mixed_precision": "bf16"
}
```

**Scaling Strategy**:
- Increase batch size to 2048
- Implement gradient checkpointing
- Add dynamic speed/quality trade-off

**Performance Targets**:
- 200+ tokens/sec on M2
- 800+ tokens/sec on dual GPU
- < 10% quality degradation at max speed

### Week 5: Fine-tuning & Special Capabilities
**Goal**: Add instruction following and unique diffusion capabilities

**Phase 5a: Instruction Fine-tuning (Days 1-3)**
```python
{
    "sft_data": "4.5M instruction pairs",  # LLaDA-scale
    "learning_rate": 1e-4,
    "prompt_masking": false,  # Only mask responses
    "response_masking": "uniform(0, 1)"
}
```

**Phase 5b: Special Capabilities (Days 4-5)**
- Arbitrary position infilling (SEDD)
- Reversal reasoning tasks (LLaDA)
- Variable-length generation (Mercury)

**Evaluation Suite**:
- Standard benchmarks (MMLU, GSM8K)
- Reversal tasks (poem completion)
- Infilling tasks (arbitrary positions)
- Speed benchmarks

## Key Schedule Adaptations

### 1. Progressive Complexity
- Week 1: Simple masking (LLaDA) → Week 2: Score entropy (SEDD) → Week 3: Hierarchical (Mercury)
- This ensures stable training before adding complexity

### 2. Hybrid Loss Schedule
```python
week_1: mask_loss = 1.0, score_loss = 0.0
week_2: mask_loss = 0.3, score_loss = 0.7
week_3: mask_loss = 0.1, score_loss = 0.9
week_4+: mask_loss = 0.0, score_loss = 1.0
```

### 3. Data Requirements
- Total: 500B tokens (scaled from LLaDA's 2.3T)
- Distribution:
  - 60% general web text
  - 20% code (GitHub, StackOverflow)
  - 10% math (ArXiv, textbooks)
  - 10% multilingual

### 4. Learning Rate Schedule (from LLaDA)
```python
def lr_schedule(step, total_steps):
    if step < 2000:  # Warmup
        return 4e-4 * (step / 2000)
    elif step < 0.5 * total_steps:  # Stable
        return 4e-4
    elif step < 0.8 * total_steps:  # Decay to 1e-4
        return 1e-4
    else:  # Final decay
        progress = (step - 0.8 * total_steps) / (0.2 * total_steps)
        return 1e-4 * (1 - 0.9 * progress)
```

### 5. Computational Budget
- Week 1: 20% (foundation)
- Week 2: 25% (score entropy is expensive)
- Week 3: 20% (architecture refinement)
- Week 4: 25% (scaling up)
- Week 5: 10% (fine-tuning)

Total: ~5000 GPU hours (scaled appropriately)

## Risk Mitigation

1. **Score Entropy Instability**
   - Keep mask prediction as auxiliary loss
   - Monitor ratio positivity
   - Fallback to pure masking if needed

2. **Speed Targets Not Met**
   - Prioritize quality over speed initially
   - Implement Mercury optimizations incrementally
   - Consider model size reduction

3. **Memory Issues**
   - Start with shorter sequences (2048)
   - Use gradient checkpointing early
   - Distribute across more nodes

## Success Metrics

1. **Week 1**: Masked prediction loss < 3.0
2. **Week 2**: Score entropy converges, perplexity improves 10%
3. **Week 3**: Generation speed > 100 tokens/sec
4. **Week 4**: Speed > 200 tokens/sec, quality maintained
5. **Week 5**: Instruction following + special capabilities demonstrated

## Conclusion

This adapted schedule leverages:
- LLaDA's proven scaling approach
- SEDD's theoretical foundations
- Mercury's speed optimizations

The progressive complexity ensures stable training while building toward a model that combines the best of all three approaches.
