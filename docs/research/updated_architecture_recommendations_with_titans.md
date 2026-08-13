# Updated Architecture Recommendations: Integrating Titans Memory

> **Provenance note (2026-08).** This repository predates an internal audit programme (see `EXPERIMENTS-LOG.md`). Performance figures quoted in older documents are frequently the *source papers'* numbers, not measurements from this code; three speedup claims were retracted as measurement artifacts (`docs/evidence/hrm-exp0003/`). Treat any number in this file as unverified unless the experiments log or evidence directory backs it.


## Overview

The Titans paper introduces a game-changing concept: neural long-term memory that learns at test time. This fundamentally changes how we should think about context handling in diffusion models.

## How Titans Changes Our Architecture Strategy

### 1. Memory Architecture Revolution

**Before Titans**: Our hybrid model relied on:
- Bidirectional attention (limited context)
- Score entropy loss (SEDD)
- Hierarchical generation (Mercury)
- Masked prediction (LLaDA)

**With Titans**: Add a persistent, learnable memory system:
```python
class MnemosyneAugmentedDiffusionLM:
    def __init__(self):
        # Previous components remain
        self.attention_blocks = ...  # Short-term memory
        self.score_head = ...        # SEDD scoring

        # NEW: Mnemosyne-style memory
        self.long_term_memory = NeuralMemory(
            memory_dim=4096,
            num_layers=8,
            surprise_threshold=0.1,
            decay_rate='adaptive'
        )

        # Memory integration strategy
        self.memory_gate = nn.Linear(8192, 4096)  # Combine memory + attention
```

### 2. Context Window Strategy Update

| Component | Original Plan | With Titans |
|-----------|--------------|-------------|
| **Training Context** | 4096 tokens | 4096 tokens (unchanged) |
| **Inference Context** | 4096 tokens | 2M+ tokens via memory |
| **Memory Type** | KV cache / None | Neural gradient-based |
| **Context Scaling** | Limited by attention | Unlimited with memory |

### 3. Revised Architecture Recommendations

#### A. Hybrid Memory-Attention Architecture

```python
def forward(self, x, memory_state=None):
    # Segment input into chunks
    segments = chunk(x, size=4096)

    for segment in segments:
        # Short-term processing (existing)
        attn_out = self.attention_blocks(segment)

        # Long-term memory update (NEW)
        memory_loss = self.compute_surprise(segment, memory_state)
        memory_grad = compute_gradient(memory_loss)
        memory_state = self.update_memory(memory_state, memory_grad)

        # Combine short and long term
        memory_out = self.long_term_memory(memory_state, segment)
        combined = self.memory_gate(concat([attn_out, memory_out]))

        # Diffusion-specific heads
        if self.use_sedd:
            scores = self.score_head(combined)
        if self.use_llada:
            masks = self.mask_head(combined)
```

#### B. Memory-Augmented Diffusion Process

For diffusion models specifically, Mnemosyne memory can track:
1. **Generation History**: What tokens were generated in previous steps
2. **Pattern Memory**: Recurring patterns in the denoising process
3. **Context Accumulation**: Building understanding over multiple passes

### 4. Implementation Phases (Revised)

#### Phase 1: Foundation + Memory Infrastructure (Week 1)
- Implement base bidirectional transformer (LLaDA-style)
- **NEW**: Add Mnemosyne memory module skeleton
- **NEW**: Implement surprise computation mechanism
- Basic mask prediction head

#### Phase 2: Memory-Aware Score Entropy (Week 2)
- Integrate SEDD score entropy loss
- **NEW**: Condition score predictions on memory state
- **NEW**: Use memory to track score evolution
- Implement memory-augmented Tweedie sampling

#### Phase 3: Test-Time Learning (Week 3)
- **NEW**: Implement gradient-based memory updates
- **NEW**: Add surprise-based storage selection
- **NEW**: Optimize memory decay mechanisms
- Integrate with Mercury's hierarchical structure

#### Phase 4: Long-Context Optimization (Week 4)
- **NEW**: Scale to 100K+ token sequences
- **NEW**: Implement efficient memory checkpointing
- Parallel generation with memory coordination
- Memory-aware speed/quality trade-offs

#### Phase 5: Advanced Capabilities (Week 5)
- Ultra-long context generation (1M+ tokens)
- Memory-based infilling (combine SEDD + Titans)
- Instruction following with persistent memory
- Cross-document coherence via memory

### 5. Key Integration Insights

#### Memory + Diffusion Synergies

1. **Persistent Noise Schedule Learning**
   - Memory learns optimal denoising patterns
   - Adapts to specific data distributions at test time
   - No need to retrain for new domains

2. **Long-Range Coherence**
   - Memory maintains global context beyond attention window
   - Ensures consistency in very long generations
   - Solves the "context fragmentation" problem

3. **Adaptive Generation**
   - Memory adjusts based on generation quality
   - High surprise → more careful generation
   - Low surprise → faster generation (Mercury-style)

#### Technical Advantages

| Feature | Without Titans | With Titans |
|---------|---------------|-------------|
| Max Context | ~8K tokens | 2M+ tokens |
| Memory Growth | O(n²) | O(1) |
| Test Adaptation | None | Continuous |
| Long Coherence | Poor | Excellent |
| Training Cost | High for long context | Same as short |

### 6. Specific Recommendations for Our Project

#### A. Architecture Configuration
```yaml
model:
  type: "MnemosyneAugmentedDiffusionLM"

  # Short-term memory (attention)
  attention:
    type: "bidirectional"
    window_size: 4096
    layers: 24

  # Long-term memory (Titans)
  memory:
    type: "neural_gradient"
    dim: 4096
    depth: 8
    update_method: "surprise_gated"
    decay: "adaptive"
    capacity: "2M_tokens_equivalent"

  # Integration
  integration:
    method: "MAG"  # Memory as Gate (best from paper)
    gate_type: "learned"
    fusion: "concatenate_project"
```

#### B. Training Strategy
1. **Stage 1**: Train without memory (baseline)
2. **Stage 2**: Add memory, freeze other components
3. **Stage 3**: Joint fine-tuning with memory
4. **Stage 4**: Test-time adaptation experiments

#### C. Unique Capabilities Enabled
1. **Book-Length Generation**: Generate coherent 100K+ token documents
2. **Contextual Infilling**: Fill gaps using full document context
3. **Adaptive Specialization**: Model adapts to domain during use
4. **Memory-Based Revision**: Edit early parts based on later context

### 7. Performance Expectations

| Metric | Original Target | With Titans |
|--------|----------------|-------------|
| Perplexity | 25-75% reduction | 30-80% reduction |
| Context Length | 4-8K | 2M+ |
| Generation Speed | 200 tok/s | 150 tok/s (memory overhead) |
| Coherence | Good (local) | Excellent (global) |
| Memory Usage | O(context²) | O(1) + memory module |

### 8. Risk Mitigation

1. **Memory Overhead**
   - Start with smaller memory modules
   - Implement checkpointing for very long contexts
   - Use memory pruning for efficiency

2. **Training Complexity**
   - Begin with pre-trained components
   - Add memory incrementally
   - Validate each integration step

3. **Test-Time Compute**
   - Optimize gradient computation
   - Batch memory updates
   - Cache frequent patterns

## Conclusion

Titans fundamentally changes the game for long-context modeling. By adding learnable test-time memory to our diffusion architecture, we can:

1. Handle essentially unlimited context
2. Adapt to new domains without retraining
3. Maintain global coherence in generation
4. Learn from the data being processed

This positions our hybrid model to be not just fast (Mercury) and theoretically sound (SEDD) and scalable (LLaDA), but also adaptable and truly long-context capable (Titans).

The key insight: **Don't just process context, remember it.**