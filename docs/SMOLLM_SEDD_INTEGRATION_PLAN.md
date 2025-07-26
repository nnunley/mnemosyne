# SmolLM → SEDD Brain Transplant Implementation Plan

## Overview

Based on DiffuCode's success and our discussion, here's a practical plan to transplant SmolLM's pretrained weights into your SEDD/Mercury architecture.

## Architecture Mapping

### SmolLM2-135M Components → SEDD Components

```python
# Direct transfers (identical architecture)
sedd.embeddings = smollm.embeddings  # Token embeddings
sedd.transformer_blocks = smollm.transformer_blocks  # Self-attention + FFN

# Adapted components
sedd.output_projection = smollm.lm_head  # Reuse for initial logits
sedd.diffusion_head = NEW  # Add diffusion-specific components
```

## Implementation Phases

### Phase 1: Minimal Adaptation (Week 1)
**Goal**: Get SEDD working with SmolLM's language understanding

```python
class SEDDWithSmolLM(nn.Module):
    def __init__(self, smollm_checkpoint="HuggingFaceTB/SmolLM2-135M"):
        super().__init__()
        
        # Load pretrained SmolLM
        self.base_model = AutoModelForCausalLM.from_pretrained(smollm_checkpoint)
        
        # Freeze most layers initially
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # Add diffusion components
        self.noise_schedule = CosineNoiseSchedule()
        self.score_head = nn.Linear(
            self.base_model.config.hidden_size,
            self.base_model.config.vocab_size
        )
        
        # Only train new components
        for param in self.score_head.parameters():
            param.requires_grad = True
```

**Training**:
- Dataset: Same as current SEDD training
- Tokens: ~10B (vs 65B for DiffuCode adaptation)
- Focus: Learning diffusion dynamics while preserving language knowledge

### Phase 2: Selective Unfreezing (Week 2-3)
**Goal**: Allow model to adapt to diffusion objective

```python
# Unfreeze in order (late → early layers)
def unfreeze_layers(model, layer_indices):
    for idx in layer_indices:
        for param in model.base_model.transformer.layers[idx].parameters():
            param.requires_grad = True
```

**Strategy**:
- Week 2: Unfreeze last 2 transformer layers
- Week 3: Unfreeze last 4 transformer layers
- Monitor perplexity to ensure language quality maintained

### Phase 3: Mercury Integration (Week 4)
**Goal**: Add parallel generation capability

```python
class MercurySmolLMSEDD(SEDDWithSmolLM):
    def parallel_generate(self, context, n_tokens=100):
        # Use SmolLM for initial understanding
        hidden_states = self.base_model.transformer(context)
        
        # Mercury parallel token generation
        all_tokens = self.mercury_parallel_sample(
            hidden_states, 
            n_tokens,
            temperature=0.8
        )
        
        return all_tokens
```

## Key Advantages

### 1. **Massive Training Speedup**
- SmolLM already understands language
- Only need to learn diffusion dynamics
- 10-100x faster than training from scratch

### 2. **Better Quality Baseline**
- Start with coherent text generation
- SmolLM's instruction-following transfers over
- Less risk of degenerate solutions

### 3. **Flexible Architecture**
- Can swap SmolLM versions (135M → 360M → 1.7B)
- Easy to experiment with different base models
- PWA merge with other models later

## Experimental Validation

### Metrics to Track
1. **Language Quality**: Track perplexity vs pure SmolLM
2. **Diffusion Quality**: Score entropy loss convergence
3. **Generation Speed**: Mercury parallel speedup
4. **Hybrid Performance**: Best of sequential + holistic

### A/B Testing
- **Baseline**: Current SEDD from scratch
- **Transplant**: SEDD with SmolLM weights
- **Hybrid**: PWA merge of both after training

## Technical Considerations

### Memory Management
```python
# SmolLM2-135M requirements
embeddings: 135M * 0.25 = 33MB (FP16)
transformer: ~250MB (FP16)
total_vram: <1GB (fits easily on RTX 4070 Ti)
```

### Training Infrastructure
- Use existing Ray cluster setup
- Single GPU sufficient for 135M model
- Checkpoint frequently during unfreezing

### Integration with Current Code
```python
# Minimal changes to existing SEDD training
if args.use_pretrained_base:
    model = SEDDWithSmolLM(args.base_model_name)
else:
    model = SEDD(vocab_size, hidden_size)  # Original
```

## Next Steps

1. **Immediate**: Test SmolLM2-135M loading and inference
2. **This Week**: Implement Phase 1 minimal adaptation
3. **Next Week**: Begin selective unfreezing experiments
4. **Month Goal**: Full Mercury+SmolLM+SEDD integration

## Risk Mitigation

- **Risk**: Language quality degradation
  - **Mitigation**: Careful unfreezing, monitor perplexity
  
- **Risk**: Diffusion training instability
  - **Mitigation**: Start with small learning rates, use gradient clipping
  
- **Risk**: Memory issues with larger models
  - **Mitigation**: Start with 135M, scale up gradually

## Expected Outcomes

- **Week 1**: Working diffusion model with SmolLM knowledge
- **Week 2-3**: Improved generation quality through adaptation
- **Week 4**: Fast parallel generation with Mercury
- **Month 2**: Production-ready model outperforming scratch training

This approach gives you the best of both worlds: SmolLM's language understanding + SEDD's holistic generation + Mercury's speed!