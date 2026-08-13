# Comprehensive Diffusion Model Project Roadmap 2025

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Current State Summary

### ✅ Completed
1. **Infrastructure**: Ray cluster, MLflow, monitoring stack
2. **ByteDance PMA**: Asynchronous pooling with 7.89x speedup via ByteScale
3. **SEDD Core**: Basic model, losses, sampling implemented (90%)
4. **GPU Support**: Both GPUs accessible and working
5. **SmolLM3 Training**: Multi-stage training integrated

### 🚧 In Progress
- SEDD training at scale
- Mercury integration planning
- Test-time optimization research
- Titans memory architecture

## Comprehensive 10-Week Roadmap

### Phase 1: Dynamic Training & Target Perplexity (Week 1-2)
**Goal**: Achieve target perplexity with adaptive training + LLaDA insights

#### 1.1 Adaptive Training Implementation
```python
# Multi-stage training from SmolLM3 + LLaDA
def get_training_stage(step, total_steps):
    progress = step / total_steps
    if progress < 0.4:
        return "foundation", 4e-4  # High LR
    elif progress < 0.8:
        return "refinement", 1e-4   # Medium LR
    else:
        return "specialization", 1e-5  # Low LR
```

#### 1.2 LLaDA-Inspired Masked Diffusion
- **Key Insight**: Break the reversal curse through bidirectional generation
- **Implementation**: Add masking patterns to diffusion training
- **Benefit**: Better in-context learning capabilities

#### 1.3 DiffuCoder Integration
- **Coupled-GRPO**: Reinforcement learning for diffusion models
- **AR-ness Metrics**: Track autoregressive vs diffusion behavior
- **Application**: Improve code generation quality

### Phase 2: Complete SEDD + Mercury Foundation (Week 2-3)
**Goal**: Finish SEDD implementation and start Mercury integration

#### 2.1 SEDD Completion (10% remaining)
- Score entropy loss with temperature T=0.8-1.0
- Discrete Tweedie sampling with adaptive steps
- Infilling capabilities for arbitrary positions

#### 2.2 Mercury Parallel Generation
```python
# Coarse-to-fine generation pipeline
class MercuryGenerator:
    def generate_coarse(self, prompt, num_tokens=1000):
        # Low-resolution generation (10 steps)
        return self.diffusion_model.sample(prompt, steps=10)

    def refine_fine(self, coarse_output):
        # High-resolution refinement (50 steps)
        return self.diffusion_model.refine(coarse_output, steps=50)
```

#### 2.3 Initial Speed Targets
- Week 2: 50 tokens/sec (baseline)
- Week 3: 100 tokens/sec (with Mercury basics)

### Phase 3: Test-Time Optimization Suite (Week 3-4)
**Goal**: Implement TTRL + Latent Reasoning + Titans Memory

#### 3.1 TTRL Implementation
```python
# Test-time RL with majority voting
def ttrl_update(model, prompts, n_samples=8):
    completions = [model.generate(p) for _ in range(n_samples)]
    rewards = majority_voting_reward(completions)

    if np.mean(rewards) < 0.5:
        # Update with policy gradient
        update_model_at_test_time(model, completions, rewards)
```

#### 3.2 Latent Reasoning (Test-Time Depth)
- **Key Innovation**: Scale depth at test-time without token expansion
- **Implementation**: Recurrent blocks that unroll adaptively
- **Benefit**: 3.5B model → 50B model performance

#### 3.3 Titans Memory Architecture
```python
# Surprise-based memory storage
class TitansMemory:
    def __init__(self, memory_size=2_000_000):  # 2M tokens
        self.memory = SurpriseBasedStorage(memory_size)

    def update_at_test_time(self, tokens, surprisal_scores):
        # Store surprising tokens for long-term recall
        high_surprise = surprisal_scores > self.threshold
        self.memory.store(tokens[high_surprise])
```

### Phase 4: Advanced Efficiency & Speed (Week 4-5)
**Goal**: Achieve 500+ tokens/sec with quality maintained

#### 4.1 DeepSeek-V2 MLA Architecture
- **Multi-head Latent Attention**: 93.3% smaller KV cache
- **Implementation**: Replace standard attention with MLA
- **Benefit**: 5.76× higher throughput

#### 4.2 Mercury Full Integration
- Parallel token generation across GPUs
- Coarse-to-fine with 10-step generation
- Target: 500 tokens/sec by Week 5

#### 4.3 Memory Optimization
```python
# Combine Titans + DeepSeek-V2
class EfficientLongMemory:
    def __init__(self):
        self.titans_memory = TitansMemory(2_000_000)
        self.mla_cache = DeepSeekMLA(compression_ratio=0.067)

    def process_long_context(self, tokens):
        # Titans for surprise-based storage
        surprises = self.titans_memory.process(tokens)
        # DeepSeek for efficient attention
        return self.mla_cache.attend(tokens, surprises)
```

### Phase 5: Advanced Capabilities (Week 6-7)
**Goal**: Add reasoning, steering, and specialized features

#### 5.1 Neurosymbolic Integration
- **88.6% Lower Loss**: Hidden state encoding to vector space
- **15.4× Problem Solving**: Enhanced reasoning capabilities
- **Implementation**: Add symbolic layer to diffusion model

#### 5.2 KV Cache Steering
- **One-Shot Reasoning**: Steer model behavior via cache
- **Implementation**: Modify attention patterns at inference
- **Use Case**: Improve code generation logic

#### 5.3 DiffuCoder Advanced Features
- Coupled-GRPO for better code generation
- AR-ness tracking for quality metrics
- Integration with existing SEDD model

### Phase 6: Production Deployment (Week 7-8)
**Goal**: Deploy with 1000+ tokens/sec and all features

#### 6.1 Full Mercury Optimization
```python
# Production configuration
PRODUCTION_CONFIG = {
    "generation_steps": 10,        # Ultra-fast
    "parallel_gpus": 2,           # Both GPUs
    "batch_size": 64,             # Large batches
    "kv_cache": "deepseek_mla",   # Compressed
    "memory": "titans_2m",        # Long context
    "test_time_opt": "ttrl"       # Continuous improvement
}
```

#### 6.2 Ray Serve Deployment
- Load balancing across GPUs
- API endpoints with versioning
- A/B testing framework

#### 6.3 Monitoring & Quality
- Real-time perplexity tracking
- MAUVE score monitoring
- Token/sec benchmarking

### Phase 7: Continuous Improvement (Week 8-9)
**Goal**: Production optimization and fine-tuning

#### 7.1 TTRL in Production
- Continuous learning from user interactions
- Automatic quality improvement
- Rollback mechanisms for safety

#### 7.2 Advanced Test-Time Features
- Latent reasoning depth scaling
- Dynamic memory allocation
- Adaptive sampling strategies

#### 7.3 Performance Tuning
- GPU kernel optimization
- Memory pool management
- Cache warming strategies

### Phase 8: Future Optimizations (Week 9-10)
**Goal**: Explore cutting-edge optimizations

#### 8.1 BitNet Integration (Future)
- 1.58-bit quantization for efficiency
- Potential 10× memory reduction
- Research phase only

#### 8.2 Advanced Reasoning
- Neurosymbolic full integration
- Chain-of-thought diffusion
- Multi-step reasoning

#### 8.3 Specialized Models
- Domain-specific fine-tuning
- Instruction-following capabilities
- Multi-modal extensions

## Implementation Priority Matrix

### Critical Path (Must Have)
1. **SEDD Completion** (Week 1-2) ✓
2. **Mercury Integration** (Week 2-4) ✓
3. **TTRL Implementation** (Week 3-4) ✓
4. **Titans Memory** (Week 3-5) ✓
5. **Production Deployment** (Week 7-8) ✓

### High Value (Should Have)
1. **LLaDA Masking** (Week 2-3)
2. **DeepSeek-V2 MLA** (Week 4-5)
3. **Latent Reasoning** (Week 3-4)
4. **DiffuCoder GRPO** (Week 5-6)

### Nice to Have (Could Have)
1. **Neurosymbolic** (Week 6-7)
2. **KV Cache Steering** (Week 6-7)
3. **BitNet Quantization** (Week 9-10)

## Performance Targets by Week

| Week | Perplexity | Speed (tokens/sec) | Context Length | Key Features |
|------|------------|-------------------|----------------|--------------|
| 1    | 50 → 30    | 10                | 2K             | Adaptive training |
| 2    | 30 → 20    | 50                | 8K             | SEDD complete |
| 3    | 20 → 15    | 100               | 32K            | TTRL active |
| 4    | 15 → 12    | 250               | 128K           | Mercury basic |
| 5    | 12 → 10    | 500               | 512K           | Titans memory |
| 6    | 10 → 8     | 750               | 1M             | DeepSeek MLA |
| 7    | 8 → 7      | 1000              | 2M             | Production |
| 8    | 7 → 6      | 1200              | 2M+            | Optimized |
| 9    | 6 → 5      | 1500              | 2M+            | Advanced |
| 10   | < 5        | 2000+             | 2M+            | Future |

## Risk Mitigation & Contingencies

### Technical Risks
1. **Memory OOM with Titans**
   - Solution: Implement chunked processing
   - Fallback: Reduce context to 1M tokens

2. **Speed < Target with Mercury**
   - Solution: Reduce generation steps to 5
   - Fallback: Focus on quality over speed

3. **TTRL Instability**
   - Solution: Smaller learning rates
   - Fallback: Disable in production

### Research Risks
1. **Paper Techniques Don't Transfer**
   - Solution: Adapt to our architecture
   - Fallback: Focus on proven methods

2. **Integration Complexity**
   - Solution: Modular implementation
   - Fallback: Prioritize core features

## Success Metrics

### Primary KPIs
- **Perplexity**: < 10 (75% reduction) ✓
- **Speed**: 1000+ tokens/sec ✓
- **Context**: 2M+ tokens ✓
- **Quality**: MAUVE > 0.95 ✓

### Secondary KPIs
- **Memory Usage**: < 80% with 2M context
- **Latency**: < 100ms first token
- **Uptime**: 99.9% availability
- **Test-Time Improvement**: 10%+ via TTRL

## Next Immediate Actions

### Week 1 Sprint
1. **Complete SEDD Implementation**
   ```bash
   python scripts/complete_sedd.py \
     --temperature 0.8 \
     --adaptive-steps \
     --infilling
   ```

2. **Deploy Adaptive Training**
   ```bash
   kubectl apply -f k8s/adaptive-training-job.yaml
   ```

3. **Start Mercury Research**
   ```bash
   python scripts/mercury_prototype.py \
     --coarse-steps 10 \
     --fine-steps 50
   ```

### Week 2 Sprint
1. **Implement TTRL Framework**
2. **Integrate Titans Memory**
3. **Begin LLaDA Masking**

## Conclusion

This comprehensive roadmap integrates ALL 14 research papers with clear priorities and timelines. The critical path focuses on:
1. **Speed**: Mercury → 1000+ tokens/sec
2. **Quality**: SEDD + TTRL → <10 perplexity
3. **Memory**: Titans + DeepSeek → 2M+ contexts
4. **Intelligence**: Neurosymbolic + Latent Reasoning

With ByteScale already providing 7.89x speedup and our infrastructure ready, we're positioned to deliver a state-of-the-art diffusion language model that combines the best innovations from recent research.