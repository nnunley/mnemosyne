# Multi-Modal Integration Notes for SEDD + Titans

## FastVLM Paper Insights (arxiv:2412.13303)

The FastVLM paper provides key insights for efficient multi-modal integration:

1. **Efficiency Challenge**: Vision encoders become inefficient at high resolutions
2. **Dual Optimization**: Reduce both encoding latency AND token count
3. **Hybrid Architecture**: FastViTHD outputs fewer tokens with faster encoding

## Integration Strategy for SEDD + Titans + Multi-Modal

### Phase 1-3: Text Foundation (Current)
- Pure text SEDD with Exercism dataset
- Establish strong language modeling baseline
- Add Titans memory for long-context handling

### Phase 4: Multi-Modal Preparation
```python
# Efficient multi-modal encoding inspired by FastVLM
class MultiModalSEDD:
    def __init__(self, config):
        # Text backbone (SEDD)
        self.text_diffusion = SEDDModel(config.text)

        # Vision encoder (FastVLM-style)
        self.vision_encoder = FastViTHD(
            output_tokens=256,  # Reduced from 1024+
            resolution_adaptive=True
        )

        # Code encoder (Tree-sitter based)
        self.code_encoder = StructuredCodeEncoder(
            languages=config.languages,
            max_ast_depth=10
        )

        # Unified discrete diffusion
        self.multimodal_diffusion = UnifiedDiscreteDiffusion(
            modalities=["text", "vision", "code"],
            vocab_size=config.unified_vocab_size
        )
```

### Key Innovations for Multi-Modal SEDD

1. **Discrete Token Unification**
   - All modalities → discrete tokens
   - Shared vocabulary space
   - Unified diffusion process

2. **Modality-Specific Surprise**
   ```python
   def compute_multimodal_surprise(self, tokens, modality):
       if modality == "vision":
           # High surprise for object boundaries
           return self.vision_surprise_detector(tokens)
       elif modality == "code":
           # High surprise for function definitions
           return self.code_surprise_detector(tokens)
       else:
           # Text surprise based on perplexity
           return self.text_surprise_detector(tokens)
   ```

3. **Cross-Modal Memory**
   - Titans memory stores cross-modal associations
   - "Seeing" code can recall related documentation
   - Vision features can trigger code generation

### Training Schedule Extension

#### Phase 4a: Modality Encoders (Week 6)
- Train efficient encoders for each modality
- Focus on token reduction (FastVLM approach)
- Validate discrete tokenization quality

#### Phase 4b: Unified Diffusion (Week 7)
- Extend SEDD to handle multi-modal tokens
- Implement modality-aware noise schedules
- Test cross-modal generation

#### Phase 4c: Cross-Modal Memory (Week 8)
- Enable Titans memory across modalities
- Train surprise detection per modality
- Implement retrieval across modalities

### Use Cases

1. **Code + Documentation**
   - Generate code with inline docs
   - Bidirectional: code→docs, docs→code
   - Memory stores function-doc pairs

2. **Vision + Code**
   - UI screenshot → implementation
   - Diagram → architecture code
   - Memory stores visual patterns

3. **Multi-Modal Infilling**
   - Fill missing code given context
   - Complete diagrams with labels
   - Cross-modal completion

### Technical Considerations

1. **Token Budget**
   ```python
   # FastVLM-inspired token allocation
   MAX_TOKENS = 2048
   allocations = {
       "text": 0.6,      # 1229 tokens
       "vision": 0.2,    # 410 tokens (compressed)
       "code": 0.2       # 410 tokens (AST-based)
   }
   ```

2. **Efficiency Metrics**
   - Encoding time per modality
   - Token compression ratio
   - Cross-modal retrieval accuracy

3. **Memory Overhead**
   - Separate memory banks per modality
   - Shared cross-modal index
   - Surprise thresholds per type

## Next Steps

1. Complete Phase 1-3 text foundation
2. Implement efficient encoders (FastVLM-style)
3. Extend SEDD for multi-modal discrete diffusion
4. Integrate cross-modal Titans memory
5. Benchmark against uni-modal baselines

The key insight is that discrete diffusion naturally extends to multiple modalities through tokenization, while Titans memory provides the cross-modal association capability needed for coherent multi-modal generation.
