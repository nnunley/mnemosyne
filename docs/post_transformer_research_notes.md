# Post-Transformer Research Notes

*Source: [Stephen Diehl's Post-Transformers Analysis](https://www.stephendiehl.com/posts/post_transformers/)*

## Key Architectural Innovations for Our Diffusion Model

### 1. Multi-Head Latent Attention (MLA)
**Relevance**: Could significantly reduce memory usage in our diffusion model attention layers.

- **Technique**: Uses learnable latent vectors as bottleneck, reducing complexity from O(L²) to O(L * N_latents)
- **Application**: Mercury's parallel token generation could benefit from MLA for longer sequences
- **Implementation Priority**: High - directly addresses memory scaling issues

### 2. Flash Attention Variants
**Relevance**: Essential for handling long sequences in diffusion models efficiently.

- **Memory Reduction**: O(N²) → O(N) memory complexity
- **SRAM-Friendly**: Processes attention in smaller blocks
- **Diffusion Context**: Critical for image patches or long text sequences
- **Implementation Priority**: High - foundational optimization

### 3. Mixture of Experts (MoE) Integration
**Relevance**: Could enable larger diffusion models while maintaining efficient inference.

- **Sparse Activation**: Only activate subset of parameters per forward pass
- **Scaling**: Massive parameter growth without proportional compute increase
- **Diffusion Application**: Different experts for different noise levels or content types
- **Implementation Priority**: Medium - requires careful routing design

## Memory and Computational Optimizations

### 1. Group Query Attention (GQA)
**Application**: Reduce KV cache size in our diffusion model attention.

- **Technique**: Share key/value projections across attention heads
- **Memory Savings**: Significant reduction in inference memory
- **Compatibility**: Works with existing transformer architectures

### 2. Ring Attention for Distribution
**Application**: Enable training on very long sequences across multiple GPUs.

- **Use Case**: Large image resolution diffusion models
- **Benefit**: Distribute sequence processing across Ray workers
- **Priority**: Low - only needed for very large sequences

### 3. RMSNorm Replacement
**Application**: Replace LayerNorm in our diffusion model for efficiency.

- **Computation**: Lighter than LayerNorm
- **Stability**: Maintains training stability
- **Easy Win**: Simple drop-in replacement

## Diffusion-Specific Research Directions

### 1. Adaptive Noise Scheduling with MoE
**Innovation**: Different experts for different noise levels in diffusion process.

```python
# Conceptual integration
class DiffusionMoEBlock:
    def forward(self, x, timestep):
        # Route based on noise level
        expert_weights = self.noise_router(timestep)
        return self.moe_layer(x, expert_weights)
```

### 2. Multi-Token Prediction for Parallel Generation
**Application**: Accelerate Mercury's parallel token generation.

- **Technique**: Predict multiple tokens simultaneously
- **Diffusion Context**: Generate multiple image patches in parallel
- **Synergy**: Combines with our existing parallel generation approach

### 3. Speculative Decoding for Inference
**Application**: Speed up SEDD inference with draft models.

- **Approach**: Use smaller model to propose tokens, larger model to verify
- **Diffusion Adaptation**: Draft noise prediction + verification
- **Implementation**: Could integrate with our Tweedie sampling

## Immediate Implementation Opportunities

### Phase 1: Memory Optimizations (Next 2 weeks)
1. **Flash Attention**: Integrate into existing attention layers
2. **RMSNorm**: Replace LayerNorm in diffusion model
3. **GQA**: Implement in attention heads

### Phase 2: Architectural Enhancements (Weeks 3-4)
1. **MLA Integration**: Experiment with latent attention bottlenecks
2. **Rotary Embeddings**: Improve positional encoding
3. **Attention Variants**: Test different attention mechanisms

### Phase 3: Advanced Features (Month 2)
1. **MoE Experiments**: Noise-level-specific experts
2. **Multi-Token Prediction**: Parallel generation enhancements
3. **Speculative Decoding**: Inference acceleration

## Research Questions for Our Project

### 1. Memory-Efficient Diffusion
- How can MLA reduce memory usage in image diffusion attention?
- What's the optimal latent dimension for diffusion tasks?
- Can we adapt Flash Attention for diffusion-specific computation patterns?

### 2. Parallel Generation Scaling
- How does MoE interact with Mercury's parallel token generation?
- Can we route different noise levels to different experts efficiently?
- What's the optimal expert count for diffusion models?

### 3. Inference Optimization
- How can speculative decoding accelerate SEDD sampling?
- What's the optimal draft model size for diffusion tasks?
- Can we combine Tweedie sampling with speculative techniques?

## Integration with Current Architecture

### Mercury + Post-Transformer Techniques
```python
class MercuryDiffusionBlock:
    def __init__(self):
        self.mla_attention = MultiHeadLatentAttention(...)
        self.moe_ffn = MixtureOfExperts(num_experts=8)
        self.rms_norm = RMSNorm(...)

    def forward(self, x, timestep):
        # Latent attention for efficiency
        attn_out = self.mla_attention(x)

        # Noise-level-specific MoE routing
        expert_weights = self.noise_router(timestep)
        ffn_out = self.moe_ffn(attn_out, expert_weights)

        return self.rms_norm(ffn_out)
```

### SEDD + Efficiency Optimizations
- Apply Flash Attention to score estimation
- Use GQA for reduced memory in entropy calculations
- Implement RMSNorm for faster normalization

## Monitoring and Metrics

### Memory Efficiency Metrics
- Memory usage per attention layer
- KV cache size reduction with GQA
- Flash Attention memory savings

### Performance Metrics
- Inference speed improvements
- Training throughput gains
- Expert utilization in MoE (if implemented)

### Quality Metrics
- Perplexity impact of efficiency optimizations
- Generation quality with parallel techniques
- Convergence speed with new architectures

## Next Steps

1. **Literature Review**: Deep dive into Flash Attention and MLA papers
2. **Prototype Implementation**: Start with RMSNorm replacement
3. **Benchmarking**: Measure memory and speed improvements
4. **Integration Planning**: Map techniques to our existing codebase
5. **Experimental Design**: Plan A/B tests for architectural changes

---

*Priority: High - These optimizations could provide significant efficiency gains for our diffusion model while maintaining or improving quality.*
