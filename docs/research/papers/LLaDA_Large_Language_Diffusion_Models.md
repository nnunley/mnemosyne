# LLaDA: Large Language Diffusion Models

**Paper**: Large Language Diffusion Models
**Authors**: Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li
**arXiv**: [2502.09992](https://arxiv.org/abs/2502.09992)
**Project Page**: https://ml-gsai.github.io/LLaDA-demo/

## Abstract

This paper challenges the predominance of autoregressive models (ARMs) in large language models (LLMs) by introducing LLaDA, a diffusion model trained from scratch under the pre-training and supervised fine-tuning (SFT) paradigm. LLaDA models distributions through a forward data masking process and a reverse process, parameterized by a vanilla Transformer to predict masked tokens.

## Key Contributions

### 1. Novel Architecture
- **Masked Diffusion Model (MDM)**: Uses discrete random masking process with mask predictor
- **Bidirectional Dependencies**: Unlike ARMs, can model bidirectional token dependencies
- **No Causal Masking**: Transformer sees entire input for predictions
- **8B Parameter Scale**: Unprecedented size for language diffusion models

### 2. Training Details
- **Pre-training**: 2.3 trillion tokens, 0.13 million H800 GPU hours
- **SFT**: 4.5 million instruction-following pairs
- **Masking Strategy**: Variable masking ratio t ∈ [0,1] sampled uniformly
- **Loss Function**: Cross-entropy computed only on masked tokens

### 3. Performance Achievements

#### Scalability
- Scales effectively up to 10²³ FLOPs computational budget
- Outperforms self-constructed ARM baselines on same data
- Strong performance on MMLU, GSM8K, and other benchmarks

#### In-Context Learning
- LLaDA 8B surpasses LLaMA2 7B on nearly all 15 zero/few-shot tasks
- Performs on par with LLaMA3 8B despite being a diffusion model
- Demonstrates that in-context learning isn't exclusive to ARMs

#### Instruction Following
- Significant improvements after SFT
- Impressive multi-turn dialogue capabilities
- Shows conditional generation abilities similar to ARMs

#### Reversal Reasoning
- Breaks the "reversal curse" that plagues ARMs
- Consistent performance on forward and reversal tasks
- Outperforms GPT-4o in reversal poem completion

## Technical Details

### Model Architecture
- **Base**: Vanilla Transformer (no causal mask)
- **Attention**: Multi-head attention (not grouped query)
- **Vocabulary**: Custom tokenizer adapted for training data
- **Sequence Length**: Fixed 4096 tokens during pre-training

### Training Process

#### Forward Process
- Gradually masks tokens independently in x₀
- Each token masked with probability t
- At t=1: fully masked sequence
- At t=0: unmasked sequence

#### Reverse Process
- Iteratively predicts masked tokens
- All masked tokens predicted simultaneously
- Simulates diffusion from t=1 to t=0

#### Loss Function
```
L(θ) = -E[1/t ∑ᵢ 1[xᵢₜ=M] log p_θ(xᵢ₀|xₜ)]
```
This loss is an upper bound on negative log-likelihood, ensuring principled generative modeling.

### Supervised Fine-Tuning
- Prompt tokens left unchanged
- Response tokens masked independently
- Conditional distribution p_θ(r₀|p₀) modeled
- Compatible with pre-training approach

### Inference
- Flexible sampling strategies
- Parallel token generation capability
- Supports various remask strategies
- Can handle arbitrary position infilling

## Implications for Our Project

### Integration with Mercury
- LLaDA's parallel token generation aligns well with Mercury's goals
- Bidirectional modeling could enhance coarse-to-fine generation
- Masked diffusion provides alternative to sequential generation

### Comparison with SEDD
- Both use diffusion-based approaches for discrete data
- LLaDA uses simpler masking strategy vs SEDD's score entropy
- Could combine LLaDA's scale with SEDD's theoretical foundations

### Potential Advantages
1. **Parallel Generation**: All masked tokens predicted simultaneously
2. **Bidirectional Context**: Better understanding of full sequence
3. **Reversal Capabilities**: Handles tasks that stump ARMs
4. **Scalability**: Proven to work at 8B parameter scale

### Implementation Considerations
- No KV caching (incompatible with approach)
- Higher memory requirements for attention
- Different optimization strategies needed
- May require new sampling algorithms

## Key Takeaways

1. **Generative Principles Matter More Than Architecture**: The paper argues that Fisher consistency and generative modeling principles, not autoregressive formulation, drive LLM capabilities.

2. **Diffusion Models Are Viable for Language**: LLaDA demonstrates that masked diffusion can match or exceed ARM performance on many tasks.

3. **Unique Capabilities**: Breaking the reversal curse shows diffusion models can solve problems ARMs struggle with.

4. **Scale Is Achievable**: 8B parameters with 2.3T tokens proves large-scale language diffusion is practical.

5. **Future Directions**: The success opens doors for hybrid approaches combining strengths of different generative modeling paradigms.

## References for Our Implementation

- Training code and infrastructure similar to standard LLM training
- Can leverage existing Transformer implementations
- Need to adapt for bidirectional attention patterns
- Sampling algorithms will need custom implementation
- Consider combining with Mercury's parallel generation ideas
