# Architecture Comparison and Integration Recommendations

## Detailed Architecture Differences

### 1. Attention Mechanisms

#### Mercury
- **Type**: Modified self-attention with coarse-to-fine structure
- **Key Features**:
  - Hierarchical attention across different granularities
  - Efficient KV caching for parallel generation
  - Dynamic attention patterns based on generation phase
- **Masking**: Flexible masking for coarse-to-fine generation

#### SEDD
- **Type**: Standard self-attention with time conditioning
- **Key Features**:
  - Encoder-only transformer (no causal masking)
  - Time embedding injection at each layer
  - Full bidirectional attention across sequence
- **Masking**: No masking - sees entire corrupted sequence

#### LLaDA
- **Type**: Vanilla multi-head attention (not grouped query)
- **Key Features**:
  - No causal masking whatsoever
  - Full bidirectional dependencies
  - Cannot use KV caching (incompatible)
- **Masking**: Input masking only (not attention masking)

### 2. Model Architecture Components

#### Mercury
```python
# Pseudo-architecture
class MercuryModel:
    - CoarseEncoder: Generates high-level structure
    - FineDecoder: Refines coarse predictions
    - ParallelGenerator: Manages batch generation
    - SpeedOptimizer: Dynamic quality/speed trade-off
```

#### SEDD
```python
# Pseudo-architecture
class SEDDModel:
    - TokenEmbedding: Standard embeddings
    - TimeEmbedding: Sinusoidal time encoding
    - TransformerBlocks: With time conditioning
    - ScoreHead: Outputs log p(y|x) for all y
    - RatioNormalizer: Ensures valid probability ratios
```

#### LLaDA
```python
# Pseudo-architecture
class LLaDAModel:
    - TokenEmbedding: Custom vocabulary embeddings
    - PositionalEncoding: Standard sinusoidal
    - TransformerBlocks: Vanilla, no modifications
    - PredictionHead: Multi-token classification
    - MaskHandler: Manages masking patterns
```

### 3. Key Architectural Differences

| Component | Mercury | SEDD | LLaDA |
|-----------|---------|------|-------|
| **Attention Type** | Hierarchical coarse-to-fine | Time-conditioned bidirectional | Pure bidirectional |
| **Causal Masking** | Flexible per phase | None | None |
| **Time Conditioning** | Implicit in generation phase | Explicit time embeddings | Implicit in mask ratio t |
| **Output Head** | Token prediction | Score ratios p(y\|x) | Masked token prediction |
| **Parallelism** | Native parallel blocks | Sequential by position | Parallel mask prediction |
| **Memory Efficiency** | KV cache optimization | No caching needed | Cannot use KV cache |
| **Position Encoding** | Hierarchical positional | Standard positional | Standard sinusoidal |

### 4. Integration Architecture Recommendations

#### Recommended Hybrid Architecture

```python
class HybridDiffusionLM:
    def __init__(self):
        # Core Components
        self.embedding = UnifiedEmbedding(
            vocab_size=128000,  # LLaDA-style large vocab
            dim=4096,
            time_conditioning=True  # SEDD-style
        )

        # Hierarchical Structure (Mercury-inspired)
        self.coarse_blocks = nn.ModuleList([
            DiffusionTransformerBlock(
                dim=4096,
                heads=32,
                attention_type='bidirectional',  # LLaDA
                time_conditioned=True,  # SEDD
                level='coarse'
            ) for _ in range(8)
        ])

        self.fine_blocks = nn.ModuleList([
            DiffusionTransformerBlock(
                dim=4096,
                heads=32,
                attention_type='bidirectional',
                time_conditioned=True,
                level='fine'
            ) for _ in range(24)
        ])

        # Output Heads
        self.score_head = ScoreEntropyHead(  # SEDD
            dim=4096,
            vocab_size=128000,
            normalize_ratios=True
        )

        self.mask_head = MaskPredictionHead(  # LLaDA
            dim=4096,
            vocab_size=128000
        )

        # Mercury-style optimization
        self.speed_controller = DynamicSpeedController(
            min_steps=10,
            max_steps=1000,
            quality_threshold=0.95
        )
```

#### Key Architectural Recommendations

1. **Attention Design**
   - Use bidirectional attention (LLaDA/SEDD style) as base
   - Add hierarchical structure (Mercury) for efficiency
   - Implement dynamic attention patterns for different generation phases

2. **Time/Noise Conditioning**
   - Adopt SEDD's explicit time conditioning for theoretical soundness
   - Combine with LLaDA's mask ratio approach for simplicity
   - Use Mercury's phase-based conditioning for speed optimization

3. **Output Design**
   - Primary: SEDD score entropy head for principled generation
   - Secondary: LLaDA mask prediction for specific tasks
   - Mercury parallel generation for speed

4. **Memory Optimizations**
   - Cannot use standard KV caching (due to bidirectional attention)
   - Implement Mercury-style batch processing
   - Use gradient checkpointing for scale

5. **Positional Encoding**
   - Standard sinusoidal (LLaDA) for simplicity
   - Option: Hierarchical encoding (Mercury) for long contexts
   - Relative position bias for better generalization

### 5. Implementation Priority

1. **Phase 1: Foundation** (Weeks 1-2)
   - Implement LLaDA-style bidirectional transformer
   - Add SEDD time conditioning
   - Basic mask prediction head

2. **Phase 2: Score Entropy** (Week 3)
   - Replace simple loss with SEDD score entropy
   - Implement ratio normalization
   - Add Tweedie sampling

3. **Phase 3: Hierarchical Structure** (Week 4)
   - Add Mercury-inspired coarse/fine blocks
   - Implement parallel generation
   - Dynamic speed control

4. **Phase 4: Optimization** (Week 5)
   - Memory-efficient attention
   - Batch optimization
   - Inference acceleration

### 6. Architecture Configuration

```yaml
# Recommended config for 8B model
model:
  type: "HybridDiffusionLM"
  params:
    dim: 4096
    n_layers: 32
    n_heads: 32
    coarse_layers: 8
    fine_layers: 24
    vocab_size: 128256
    max_seq_len: 4096

attention:
  type: "bidirectional"
  use_time_conditioning: true
  hierarchical: true

loss:
  primary: "score_entropy"
  auxiliary: "mask_prediction"
  weights: [0.8, 0.2]

training:
  batch_size: 1280
  learning_rate: 4e-4
  warmup_steps: 2000
  total_tokens: 2.3T
```

### 7. Key Takeaways

1. **Don't use causal masking** - All three models benefit from bidirectional attention
2. **Hierarchical structure is key** for Mercury's speed - adapt this
3. **Time conditioning is essential** for SEDD's theoretical guarantees
4. **Scale matters** - LLaDA proves 8B is achievable with proper architecture
5. **Hybrid outputs** enable both principled generation and practical applications
