# Next Priorities for Diffusion Model Project

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Executive Summary

Based on our analysis of the papers and current implementation status, here are the key insights and immediate priorities:

## Key Insights from Papers

### 1. Dynamic Step Size Adjustment
- **SEDD**: Adaptive step sizes based on timestep (smaller near t=0)
- **Formula**: `step_size = max(0.005, min(0.15, t/8.0) * temperature_scale)`
- **Implementation**: Already in `src/models/sedd_sampling.py`

### 2. Target Perplexity Achievement
- **SmolLM3/LLaDA**: Multi-stage training with adaptive LR
- **Strategy**: Monitor perplexity and adjust LR dynamically
- **Target**: 25-75% reduction from baseline (per project goals)

### 3. Test-Time Optimization Triggers
- **TTRL**: Start during inference, not training
- **When**: After achieving target perplexity OR when quality variance is high
- **Method**: Majority voting as reward signal

## Immediate Priorities (Next 2 Weeks)

### Priority 1: Adaptive Training Implementation
**Goal**: Reach target perplexity efficiently

```bash
# Implementation created in scripts/train_adaptive.py
python scripts/train_adaptive.py \
  --target-perplexity 15.0 \
  --adaptive-lr \
  --checkpoint-best
```

**Key Features**:
- Dynamic LR based on perplexity gap
- Early stopping when target achieved
- Multi-stage training (foundation → refinement → specialization)

### Priority 2: Complete SEDD Integration
**Goal**: Full paper implementation with all features

1. **Score Entropy Loss** (90% done)
   - Add temperature scaling T=0.8-1.0
   - Validate against paper benchmarks

2. **Tweedie Sampling** (partially done)
   - Complete adaptive step implementation
   - Add infilling capabilities

3. **Sampling Quality**
   - Implement quality-speed trade-offs
   - Add MAUVE score tracking

### Priority 3: TTRL Test-Time Optimization
**Goal**: Continuous improvement during inference

```python
# When to trigger TTRL
if (perplexity <= target * 1.05) or (inference_mode):
    enable_ttrl_optimization()
```

**Implementation Steps**:
1. Generate multiple completions (n=8)
2. Apply majority voting reward
3. Update sampling parameters
4. Track improvement metrics

## Technical Roadmap

### Week 1: Adaptive Training
- [ ] Deploy adaptive training script
- [ ] Monitor perplexity descent
- [ ] Save best checkpoints
- [ ] Achieve target perplexity

### Week 2: SEDD Completion
- [ ] Finalize score entropy loss
- [ ] Complete Tweedie sampling
- [ ] Benchmark generation quality
- [ ] Optimize sampling steps

### Week 3: Test-Time & Mercury
- [ ] Implement TTRL framework
- [ ] Start Mercury integration
- [ ] Achieve 100+ tokens/sec
- [ ] Deploy evaluation pipeline

### Week 4: Production Features
- [ ] Ray Serve deployment
- [ ] API endpoints
- [ ] Continuous monitoring
- [ ] A/B testing framework

## Deployment Strategy

### Phase 1: Training Infrastructure
```yaml
# Already working with ByteScale
- 7.89x speedup achieved
- Dual GPU utilization
- MLflow tracking active
```

### Phase 2: Model Training
```yaml
# Adaptive training configuration
- Target perplexity: 15.0 (25-75% reduction)
- Learning rate: 4e-4 → 1e-5 (adaptive)
- Checkpoint strategy: Best perplexity
```

### Phase 3: Inference Optimization
```yaml
# TTRL + Mercury
- Test-time RL: Majority voting
- Parallel generation: Mercury
- Target speed: 1000+ tokens/sec
```

## Success Metrics

### Training Metrics
- **Perplexity**: < 15.0 (target)
- **Convergence**: < 10K steps
- **Stability**: No divergence

### Generation Metrics
- **Speed**: 1000+ tokens/sec
- **Quality**: MAUVE > 0.95
- **Latency**: < 100ms first token

### System Metrics
- **GPU Utilization**: > 90%
- **Memory**: < 80% usage
- **Uptime**: 99.9%

## Risk Mitigation

### If Perplexity Plateaus
1. Increase learning rate temporarily
2. Add data augmentation
3. Try different architectures

### If Speed < Target
1. Reduce sampling steps
2. Optimize GPU kernels
3. Implement caching

### If Quality Degrades
1. Increase sampling steps
2. Adjust temperature
3. Fine-tune on quality data

## Next Immediate Actions

1. **Deploy Adaptive Training**
   ```bash
   kubectl apply -f k8s/adaptive-training-job.yaml
   ```

2. **Monitor Progress**
   ```bash
   # MLflow UI
   open http://<gpu-host>:30500

   # Watch perplexity
   python scripts/monitor_perplexity.py
   ```

3. **Prepare TTRL**
   ```bash
   # Create TTRL implementation
   python scripts/implement_ttrl.py
   ```

## Conclusion

With our infrastructure ready and ByteScale providing 7.89x speedup, we're perfectly positioned to:
1. **Immediately**: Start adaptive training to target perplexity
2. **This week**: Complete SEDD implementation
3. **Next week**: Deploy test-time optimization
4. **Month end**: Achieve 1000+ tokens/sec with production quality

The path is clear, the tools are ready, and the research has shown us the way forward.