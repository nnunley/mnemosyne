# The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits

**Authors**: Shuming Ma*, Hongyu Wang*, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Li Dong, Ruiping Wang, Jilong Xue, Furu Wei⋄

**Affiliation**: Microsoft Research, University of Chinese Academy of Sciences
**arXiv**: [2402.17764v1](https://arxiv.org/abs/2402.17764)
**Date**: February 27, 2024

*Equal contribution. ⋄Corresponding author.

## Abstract

Recent research, such as BitNet, is paving the way for a new era of 1-bit Large Language Models (LLMs). In this work, we introduce a 1-bit LLM variant, namely BitNet b1.58, in which every single parameter (or weight) of the LLM is ternary {-1, 0, 1}. It matches the full-precision (i.e., FP16 or BF16) Transformer LLM with the same model size and training tokens in terms of both perplexity and end-task performance, while being significantly more cost-effective in terms of latency, memory, throughput, and energy consumption. More profoundly, the 1.58-bit LLM defines a new scaling law and recipe for training new generations of LLMs that are both high-performance and cost-effective. Furthermore, it enables a new computation paradigm and opens the door for designing specific hardware optimized for 1-bit LLMs.

## 1. The Era of 1-bit LLMs

In recent years, the field of AI has seen a rapid growth in the size and capabilities of Large Language Models (LLMs). These models have demonstrated remarkable performance in a wide range of natural language processing tasks, but their increasing size has posed challenges for deployment and raised concerns about their environmental and economic impact due to high energy consumption.

One approach to address these challenges is to use post-training quantization to create low-bit models for inference. This technique reduces the precision of weights and activations, significantly reducing the memory and computational requirements of LLMs. The trend has been to move from 16 bits to lower bits, such as 4-bit variants. However, post-training quantization is sub-optimal, even though it is widely used in industry LLMs.

Recent work on 1-bit model architectures, such as BitNet, presents a promising direction for reducing the cost of LLMs while maintaining their performance. Vanilla LLMs are in 16-bit floating values (i.e., FP16 or BF16), and the bulk of any LLMs is matrix multiplication. Therefore, the major computation cost comes from the floating-point addition and multiplication operations. In contrast, the matrix multiplication of BitNet only involves integer addition, which saves orders of energy cost for LLMs. As the fundamental limit to compute performance in many chips is power, the energy savings can also be translated into faster computation.

In addition to computation, the process of transferring model parameters from DRAM to the memory of an on-chip accelerator (e.g., SRAM) can be expensive during inference. There have been attempts to enlarge SRAM to improve throughput, but this introduces significantly higher costs than DRAM. Compared to full-precision models, 1-bit LLMs have a much lower memory footprint from both a capacity and bandwidth standpoint. This can significantly reduce the cost and time of loading weights from DRAM, leading to faster and more efficient inference.

In this work, we introduce a significant 1-bit LLM variant called **BitNet b1.58**, where every parameter is ternary, taking on values of {-1, 0, 1}. We have added an additional value of 0 to the original 1-bit BitNet, resulting in 1.58 bits in the binary system. BitNet b1.58 retains all the benefits of the original 1-bit BitNet, including its new computation paradigm, which requires almost no multiplication operations for matrix multiplication and can be highly optimized. Additionally, it has the same energy consumption as the original 1-bit BitNet and is much more efficient in terms of memory consumption, throughput and latency compared to FP16 LLM baselines.

Furthermore, BitNet b1.58 offers two additional advantages:
1. **Stronger modeling capability** due to its explicit support for feature filtering, made possible by the inclusion of 0 in the model weights
2. **Matching performance** - experiments show that BitNet b1.58 can match full precision (FP16) baselines in terms of both perplexity and end-task performance, starting from a 3B size

## 2. BitNet b1.58

BitNet b1.58 is based on the BitNet architecture, which is a Transformer that replaces `nn.Linear` with `BitLinear`. It is trained from scratch, with 1.58-bit weights and 8-bit activations. Compared to the original BitNet, it introduces some modifications:

### Quantization Function

To constrain the weights to -1, 0, or +1, we adopt an **absmean quantization function**. It first scales the weight matrix by its average absolute value, and then round each value to the nearest integer among {-1, 0, +1}:

```
W̃ = RoundClip(W/(γ+ε), -1, 1)
RoundClip(x, a, b) = max(a, min(b, round(x)))
γ = (1/nm) Σ|Wij|
```

The quantization function for activations follows the same implementation in BitNet, except that we do not scale the activations before the non-linear functions to the range [0, Qb]. Instead, the activations are all scaled to [-Qb, Qb] per token to get rid of the zero-point quantization. This is more convenient and simple for both implementation and system-level optimization, while introducing negligible effects to the performance.

### LLaMA-alike Components

The architecture of LLaMA has been the de-facto backbone for open-source LLMs. To embrace the open-source community, BitNet b1.58 adopts the LLaMA-alike components:
- **RMSNorm** for layer normalization
- **SwiGLU** activation function
- **Rotary embedding** for positional encoding
- **Removes all biases**

This design allows BitNet b1.58 to be integrated into popular open-source software (e.g., Huggingface, vLLM, and llama.cpp) with minimal effort.

## 3. Results

We compared BitNet b1.58 to our reproduced FP16 LLaMA LLM in various sizes. To ensure a fair comparison, we pre-trained the models on the RedPajama dataset for 100 billion tokens. We evaluated the zero-shot performance on a range of language tasks, including:
- ARC-Easy, ARC-Challenge
- Hellaswag, Winogrande
- PIQA, OpenbookQA
- BoolQ

We also reported the validation perplexity on the WikiText2 and C4 datasets.

### Performance Comparison

| Model Size | Memory (GB) | Latency (ms) | PPL |
|------------|-------------|--------------|-----|
| LLaMA 700M | 2.08 (1.00x) | 1.18 (1.00x) | 12.33 |
| BitNet b1.58 700M | 0.80 (2.60x) | 0.96 (1.23x) | 12.87 |
| LLaMA 1.3B | 3.34 (1.00x) | 1.62 (1.00x) | 11.25 |
| BitNet b1.58 1.3B | 1.14 (2.93x) | 0.97 (1.67x) | 11.29 |
| LLaMA 3B | 7.89 (1.00x) | 5.07 (1.00x) | 10.04 |
| BitNet b1.58 3B | 2.22 (3.55x) | 1.87 (2.71x) | 9.91 |
| BitNet b1.58 3.9B | 2.38 (3.32x) | 2.11 (2.40x) | 9.62 |

### Zero-shot Task Performance

| Model Size | ARCe | ARCc | HS | BQ | OQ | PQ | WGe | Avg |
|------------|------|------|----|----|----|----|-----|-----|
| LLaMA 700M | 54.7 | 23.0 | 37.0 | 60.0 | 20.2 | 68.9 | 54.8 | 45.5 |
| BitNet b1.58 700M | 51.8 | 21.4 | 35.1 | 58.2 | 20.0 | 68.1 | 55.2 | 44.3 |
| LLaMA 1.3B | 56.9 | 23.5 | 38.5 | 59.1 | 21.6 | 70.0 | 53.9 | 46.2 |
| BitNet b1.58 1.3B | 54.9 | 24.2 | 37.7 | 56.7 | 19.6 | 68.8 | 55.8 | 45.4 |
| LLaMA 3B | 62.1 | 25.6 | 43.3 | 61.8 | 24.6 | 72.1 | 58.2 | 49.7 |
| BitNet b1.58 3B | 61.4 | 28.3 | 42.9 | 61.5 | 26.6 | 71.5 | 59.3 | 50.2 |
| BitNet b1.58 3.9B | 64.2 | 28.7 | 44.2 | 63.5 | 24.2 | 73.2 | 60.5 | 51.2 |

**Key Findings:**
- BitNet b1.58 starts to match full precision LLaMA LLM at 3B model size in terms of perplexity
- 3B BitNet b1.58 is 2.71x faster and uses 3.55x less GPU memory than LLaMA 3B
- BitNet b1.58 3.9B is 2.4x faster, consumes 3.32x less memory, but performs significantly better than LLaMA 3B

### Scaling Analysis

**Memory and Latency**: We scaled up the model size to 7B, 13B, and 70B. The speed-up increases as the model size scales:
- BitNet b1.58 70B is **4.1x faster** than LLaMA 70B
- Memory consumption follows similar trends
- The time cost for nn.Linear grows with model size

**Energy Consumption**:
- BitNet b1.58 saves **71.4x arithmetic operations energy** for matrix multiplication on 7nm chips
- Energy efficiency increases with model size
- Majority of BitNet b1.58 computation is INT8 addition vs FP16 addition/multiplication in LLaMA

**Throughput**:
- BitNet b1.58 70B supports **11x larger batch sizes** than LLaMA 70B
- Results in **8.9x higher throughput**
- Measured on two 80GB A100 cards with pipeline parallelism

### New Scaling Law

BitNet b1.58 enables a new scaling law with respect to model performance and inference cost:

- **13B BitNet b1.58** is more efficient than **3B FP16 LLM** (latency, memory, energy)
- **30B BitNet b1.58** is more efficient than **7B FP16 LLM** (latency, memory, energy)
- **70B BitNet b1.58** is more efficient than **13B FP16 LLM** (latency, memory, energy)

### Training with 2T Tokens

To test scalability in terms of training tokens, we trained BitNet b1.58 with 2T tokens following the StableLM-3B data recipe:

| Model | Tokens | Winogrande | PIQA | SciQ | LAMBADA | ARC-easy | Avg |
|-------|--------|------------|------|------|---------|----------|-----|
| StableLM-3B | 2T | 64.56 | 76.93 | 90.75 | 66.09 | 67.78 | 73.22 |
| BitNet b1.58 3B | 2T | 66.37 | 78.40 | 91.20 | 67.63 | 68.12 | 74.34 |

BitNet b1.58 achieves superior performance on all end tasks, indicating strong generalization capabilities.

## 4. Discussion and Future Work

### 1-bit Mixture-of-Experts (MoE) LLMs

Mixture-of-Experts (MoE) have proven cost-effective for LLMs but suffer from high memory consumption and inter-chip communication overhead. 1.58-bit LLMs address these challenges by:
- Reducing memory footprint and device requirements
- Significantly reducing activation transfer overhead
- Potentially enabling entire models on single chips

### Native Support of Long Sequence in LLMs

Long sequence handling is critical for modern LLMs. BitNet b1.58 advances this by:
- Reducing activations from 16 bits to 8 bits
- Doubling context length for same resources
- Potential for further compression to 4 bits or lower

### LLMs on Edge and Mobile

1.58-bit LLMs enable deployment on edge and mobile devices by:
- Dramatically reducing memory and energy requirements
- CPU-friendly computation (important for edge devices)
- Enabling new applications previously impossible on resource-constrained devices

### New Hardware for 1-bit LLMs

The paper calls for designing specialized hardware optimized for 1-bit LLMs, similar to recent work like Groq's LPUs. The new computation paradigm of BitNet b1.58 enables novel hardware architectures.

## Technical Implementation Details

### Quantization Process
1. **Weight Quantization**: Scale by average absolute value, then round to {-1, 0, 1}
2. **Activation Quantization**: Scale to [-Qb, Qb] per token
3. **Training**: From scratch with 1.58-bit weights and 8-bit activations

### Architecture Components
- **Transformer backbone** with BitLinear layers
- **Compatible with existing frameworks** (minimal code changes)
- **LLaMA-style components** for community adoption

### Optimization Opportunities
- **Matrix multiplication**: Primarily integer addition operations
- **Memory efficiency**: Reduced parameter storage and transfer
- **Hardware optimization**: Specialized chips for 1-bit operations

## Conclusions

BitNet b1.58 represents a paradigm shift in LLM design, demonstrating that:

1. **Extreme quantization** (1.58 bits) can match full-precision performance
2. **Significant efficiency gains** are possible (up to 71.4x energy reduction)
3. **New scaling laws** emerge for cost-effective LLM deployment
4. **Hardware specialization** opportunities exist for 1-bit computation

This work opens the door to a new era of efficient, high-performance large language models that can be deployed at scale with dramatically reduced computational and energy costs.

---

## References

[Full reference list from the original paper including 29 citations covering quantization, LLM architectures, evaluation benchmarks, and hardware optimization]

**Note**: This document is a comprehensive summary of the BitNet b1.58 paper. For complete technical details, mathematical derivations, and full experimental results, please refer to the original paper at https://arxiv.org/abs/2402.17764.
