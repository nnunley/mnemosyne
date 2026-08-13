# Research Paper Integration Map

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Core Architecture Papers

### 🎯 Primary Implementation (Weeks 1-4)
```mermaid
graph TD
    SEDD[SEDD - Score Entropy Diffusion<br/>Core Algorithm]
    Mercury[Mercury - Parallel Generation<br/>1000+ tokens/sec]
    TTRL[TTRL - Test-Time RL<br/>211% improvement]

    SEDD --> Mercury
    SEDD --> TTRL
    Mercury --> Production[Production System]
    TTRL --> Production
```

### 🧠 Memory & Context Papers (Weeks 3-5)
```mermaid
graph TD
    Titans[Titans - Test-Time Memory<br/>2M+ tokens]
    DeepSeek[DeepSeek-V2 - MLA<br/>93.3% cache reduction]
    LLaDA[LLaDA - Masked Diffusion<br/>Reversal curse solution]

    Titans --> LongContext[Long Context Support]
    DeepSeek --> LongContext
    LLaDA --> Quality[Generation Quality]
```

**Reference Implementation**: [Titans PyTorch](https://raw.githubusercontent.com/lucidrains/titans-pytorch/main/titans_pytorch/titans.py)

### ⚡ Optimization Papers (Weeks 4-6)
```mermaid
graph TD
    ByteScale[ByteScale - Data Partitioning<br/>7.89x speedup ✅]
    BytePMA[ByteDance PMA - Model Merging<br/>40-60% speedup ✅]
    SmolLM3[SmolLM3 - Training Strategy<br/>Multi-stage ✅]

    ByteScale --> Training[Efficient Training]
    BytePMA --> Training
    SmolLM3 --> Training
```

### 🔬 Advanced Features Papers (Weeks 6-8)
```mermaid
graph TD
    Neuro[Neurosymbolic - Reasoning<br/>15.4x problem solving]
    DiffuCoder[DiffuCoder - Code Generation<br/>Coupled-GRPO]
    Latent[Latent Reasoning - Depth Scaling<br/>3.5B→50B performance]
    KVCache[KV Cache Steering<br/>One-shot reasoning]

    Neuro --> Advanced[Advanced Capabilities]
    DiffuCoder --> Advanced
    Latent --> Advanced
    KVCache --> Advanced
```

## Integration Timeline

### Phase 1: Foundation (Weeks 1-2)
- **SEDD** (90% done) → Complete score entropy loss
- **SmolLM3** (✅ integrated) → Multi-stage training
- **LLaDA insights** → Masked diffusion patterns

### Phase 2: Speed & Scale (Weeks 2-4)
- **Mercury** → Parallel token generation
- **ByteScale** (✅ done) → 7.89x training speedup
- **ByteDance PMA** (✅ done) → Asynchronous pooling

### Phase 3: Test-Time Magic (Weeks 3-5)
- **TTRL** → Majority voting rewards
- **Titans** → Surprise-based memory
- **Latent Reasoning** → Adaptive depth scaling

### Phase 4: Efficiency (Weeks 4-6)
- **DeepSeek-V2** → MLA compression
- **DiffuCoder** → GRPO for quality
- **Memory optimization** → 2M+ context

### Phase 5: Intelligence (Weeks 6-8)
- **Neurosymbolic** → Enhanced reasoning
- **KV Cache Steering** → Inference control
- **Advanced features** → Production ready

### Phase 6: Future (Weeks 9-10)
- **BitNet** → 1.58-bit quantization
- **Research exploration** → Next innovations

## Key Synergies

### Speed Synergies
```
Mercury + ByteScale + DeepSeek-V2 = 1000+ tokens/sec
- Mercury: Parallel generation (10x)
- ByteScale: Efficient data loading (7.89x)
- DeepSeek: Compressed attention (5.76x)
```

### Quality Synergies
```
SEDD + TTRL + LLaDA + DiffuCoder = Superior Generation
- SEDD: Core diffusion quality
- TTRL: Test-time improvement (211%)
- LLaDA: Bidirectional understanding
- DiffuCoder: Code-specific optimization
```

### Memory Synergies
```
Titans + DeepSeek-V2 + Latent = 2M+ Context
- Titans: Surprise-based storage
- DeepSeek: 93.3% compression
- Latent: Depth without tokens
```

### Intelligence Synergies
```
Neurosymbolic + KV Steering + TTRL = Smart System
- Neurosymbolic: 15.4x problem solving
- KV Steering: One-shot adaptation
- TTRL: Continuous learning
```

## Implementation Priority

### 🔴 Critical Path (Must Have)
1. SEDD completion (Week 1)
2. Mercury basics (Week 2-3)
3. TTRL framework (Week 3)
4. Titans memory (Week 4)
5. Production deployment (Week 7)

### 🟡 High Value (Should Have)
1. LLaDA masking (Week 2)
2. DeepSeek MLA (Week 4)
3. Latent reasoning (Week 5)
4. DiffuCoder GRPO (Week 6)

### 🟢 Nice to Have (Could Have)
1. Neurosymbolic (Week 7)
2. KV Cache steering (Week 8)
3. BitNet quantization (Week 10)

## Expected Outcomes

### By Paper Implementation
| Paper | Expected Benefit | Validation Metric |
|-------|-----------------|-------------------|
| SEDD | 25-75% perplexity reduction | Perplexity < 10 |
| Mercury | 1000+ tokens/sec | Speed benchmark |
| TTRL | 211% quality improvement | MAUVE > 0.95 |
| Titans | 2M+ token context | Memory test |
| DeepSeek | 93.3% cache reduction | Memory usage |
| LLaDA | Break reversal curse | Bidirectional tests |
| Neurosymbolic | 15.4x problem solving | Reasoning benchmarks |
| ByteScale | 7.89x training speed | ✅ Achieved |
| SmolLM3 | Better convergence | ✅ Integrated |

## Risk Management

### Technical Risks by Paper
- **Mercury**: May not reach 1000 tokens/sec → Fallback to 500
- **Titans**: OOM with 2M tokens → Chunk processing
- **TTRL**: Instability → Smaller learning rates
- **Neurosymbolic**: Complex integration → Modular approach

### Mitigation Strategy
1. Implement papers in priority order
2. Validate each integration independently
3. Maintain fallback options
4. Focus on proven techniques first

## Conclusion

This integration map shows how 14 research papers combine to create a state-of-the-art diffusion language model:
- **Speed**: Mercury + ByteScale + DeepSeek
- **Quality**: SEDD + TTRL + LLaDA
- **Scale**: Titans + DeepSeek memory
- **Intelligence**: Neurosymbolic + reasoning

The papers complement each other, with minimal overlap and maximum synergy.