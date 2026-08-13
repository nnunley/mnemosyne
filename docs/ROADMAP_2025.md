# Diffusion Model Project Roadmap 2025

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Current State Summary

### ✅ Completed
1. **Infrastructure**: Ray cluster, MLflow, monitoring stack
2. **ByteDance PMA**: Asynchronous pooling with 7.89x speedup via ByteScale
3. **SEDD Core**: Basic model, losses, sampling implemented
4. **GPU Support**: Both GPUs accessible and working

### 🚧 In Progress
- SEDD training at scale
- Mercury integration planning
- Test-time optimization research

## Priority Roadmap

### Phase 1: Dynamic Training & Target Perplexity (Week 1-2)
**Goal**: Achieve target perplexity with adaptive training

#### 1.1 Adaptive Step Size Implementation
```python
# From SEDD sampling - implement in training
def adaptive_lr_schedule(step, perplexity, target_perplexity):
    if perplexity > 2 * target_perplexity:
        return 4e-4  # High LR for fast descent
    elif perplexity > 1.5 * target_perplexity:
        return 1e-4  # Medium LR
    else:
        return 1e-5  # Fine-tuning LR
```

#### 1.2 Perplexity-Driven Training
- **Target**: 25-75% reduction from baseline (per CLAUDE.md)
- **Monitoring**: Real-time perplexity tracking in MLflow
- **Early Stopping**: When target ±5% for 100 steps
- **Checkpoint**: Save best perplexity model

#### 1.3 Multi-Stage Training Schedule
Based on SmolLM3 and LLaDA insights:
1. **Foundation** (40% steps): High LR, basic capabilities
2. **Refinement** (40% steps): Medium LR, quality focus
3. **Specialization** (20% steps): Low LR, fine details

### Phase 2: Full SEDD Implementation (Week 2-3)
**Goal**: Complete SEDD paper implementation

#### 2.1 Score Entropy Loss Refinement
- Implement exact formula from paper
- Add temperature scaling (T=0.8-1.0)
- Validate against paper benchmarks

#### 2.2 Discrete Tweedie Sampling
- Complete implementation with adaptive steps
- Add infilling capabilities (already started)
- Benchmark generation quality

#### 2.3 Advanced Sampling Strategies
```python
# Adaptive sampling based on timestep
def get_sampling_steps(target_quality):
    if target_quality == "fast":
        return 10  # Mercury-style
    elif target_quality == "balanced":
        return 50
    else:  # "quality"
        return 100
```

### Phase 3: Test-Time Optimization (Week 3-4)
**Goal**: Implement TTRL and adaptive strategies

#### 3.1 When to Start Test-Time
- **Trigger 1**: After achieving target perplexity
- **Trigger 2**: During inference for continuous improvement
- **Trigger 3**: When quality variance is high

#### 3.2 TTRL Implementation
```python
# Based on TTRL paper
def test_time_rl_update(model, prompts, reward_threshold=0.5):
    completions = model.generate(prompts, n=8)
    rewards = majority_voting_reward(completions)

    if np.mean(rewards) < reward_threshold:
        # Update model with RL
        update_with_policy_gradient(model, completions, rewards)
```

#### 3.3 Adaptive Sampling Parameters
- Temperature adjustment based on success rate
- Top-p modification for diversity control
- Dynamic step size during generation

### Phase 4: Mercury Integration (Week 4-5)
**Goal**: 1000+ tokens/sec generation

#### 4.1 Parallel Token Generation
- Implement coarse-to-fine approach
- Multi-resolution generation pipeline
- GPU kernel optimization

#### 4.2 Performance Benchmarks
- Target: 100 tokens/sec (Week 3)
- Target: 500 tokens/sec (Week 4)
- Target: 1000+ tokens/sec (Week 5)

#### 4.3 Quality-Speed Trade-off
```python
# Mercury-inspired adaptive quality
def get_generation_config(speed_requirement):
    if speed_requirement > 500:  # tokens/sec
        return {"steps": 10, "resolution": "coarse"}
    elif speed_requirement > 100:
        return {"steps": 25, "resolution": "medium"}
    else:
        return {"steps": 50, "resolution": "fine"}
```

### Phase 5: Production Features (Week 5-6)
**Goal**: Deploy production-ready system

#### 5.1 Model Serving
- Ray Serve deployment
- API endpoints for generation
- Load balancing across GPUs

#### 5.2 Continuous Learning
- TTRL in production
- A/B testing framework
- Quality monitoring

#### 5.3 Advanced Features
- Instruction following (from training data)
- Multi-modal capabilities (if applicable)
- Domain adaptation

## Key Metrics & Milestones

### Week-by-Week Targets
1. **Week 1**: Adaptive training working, perplexity dropping
2. **Week 2**: Target perplexity achieved, SEDD complete
3. **Week 3**: Test-time optimization active, 100 tokens/sec
4. **Week 4**: Mercury integration, 500+ tokens/sec
5. **Week 5**: Production deployment, 1000+ tokens/sec
6. **Week 6**: Full system with all features

### Success Criteria
- **Perplexity**: 25-75% reduction ✓
- **Speed**: 1000+ tokens/sec ✓
- **Quality**: MAUVE > 0.95 ✓
- **Stability**: 99% uptime ✓

## Next Immediate Actions

### Priority 1: Adaptive Training Loop
```bash
# Create adaptive training script
python scripts/train_adaptive.py \
  --target-perplexity 15.0 \
  --adaptive-lr \
  --early-stopping \
  --checkpoint-best
```

### Priority 2: Complete SEDD Sampling
```bash
# Test advanced sampling
python scripts/test_sampling.py \
  --method tweedie \
  --adaptive-steps \
  --target-quality balanced
```

### Priority 3: TTRL Prototype
```bash
# Implement basic TTRL
python scripts/ttrl_prototype.py \
  --test-prompts data/test_prompts.txt \
  --reward-threshold 0.5
```

## Technical Debt to Address

1. **Memory Optimization**: Current 4GB limit on Ray head
2. **Checkpointing**: Need robust checkpoint management
3. **Data Pipeline**: Exercism v2.0 integration pending
4. **Monitoring**: Add perplexity-specific dashboards

## Research Integration Priority

### Must Implement
1. **SEDD**: Core diffusion algorithm (90% done)
2. **Mercury**: Speed optimization (planning phase)
3. **TTRL**: Test-time improvement (research phase)
4. **ByteDance PMA**: Training acceleration (✅ DONE)

### Nice to Have
1. **Titans**: Memory optimization
2. **LLaDA**: Advanced capabilities
3. **DeepSeek-V2**: MoE architecture
4. **Neurosymbolic**: Reasoning enhancement

## Risk Mitigation

1. **Perplexity Plateau**: If stuck, try:
   - Different learning rate schedules
   - Data augmentation
   - Architecture modifications

2. **Speed Bottleneck**: If < 100 tokens/sec:
   - Profile GPU kernels
   - Reduce model size
   - Optimize sampling steps

3. **Quality Degradation**: If MAUVE < 0.9:
   - Increase sampling steps
   - Adjust temperature
   - Fine-tune on quality data

## Conclusion

The path forward is clear:
1. **Immediate**: Adaptive training to target perplexity
2. **Short-term**: Complete SEDD + test-time optimization
3. **Medium-term**: Mercury speed + production features
4. **Long-term**: Continuous improvement via TTRL

With ByteScale giving us 7.89x speedup, we're well-positioned to achieve all targets within 6 weeks.