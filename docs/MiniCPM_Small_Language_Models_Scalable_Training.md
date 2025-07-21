# MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies

**Authors**: Shengding Hu and 24 others  
**ArXiv**: 2404.06395  
**Date**: April 2024  
**URL**: https://arxiv.org/abs/2404.06395  
**Project Page**: https://shengdinghu.notion.site/MiniCPM-Unveiling-the-Potential-of-End-side-Large-Language-Models-d4d3a8c426424654a4e80e42a711cb20

## Abstract

The burgeoning interest in developing Large Language Models (LLMs) with up to trillion parameters has been met with concerns regarding resource efficiency and practical expense. This paper explores Small Language Models (SLMs) as a resource-efficient alternative, presenting MiniCPM, a series of SLMs that achieve performance comparable to 7B-13B parameter models while using only 1.2B-2.4B parameters.

## Key Models

### Base Models
- **MiniCPM-2.4B**: 2.4B non-embedding parameters
- **MiniCPM-1.2B**: 1.2B non-embedding parameters

Both models rank preeminently in their respective 2B and 1B scale categories.

### Model Family Extensions
- **MiniCPM-DPO**: Direct Preference Optimization variant
- **MiniCPM-MoE**: Mixture of Experts variant
- **MiniCPM-128K**: Extended context length variant
- **MiniCPM-V**: Multimodal vision-language models

## Technical Innovations

### 1. Warmup-Stable-Decay (WSD) Learning Rate Scheduler
- Enables continuous training and domain adaptation
- Allows efficient study of data-model scaling laws
- Avoids extensive retraining experiments
- Derives higher compute-optimal data-model ratios than Chinchilla

### 2. Architecture Optimizations
- **Vocabulary Size**: 
  - 122,753 tokens for MiniCPM-2.4B
  - 73,440 tokens for MiniCPM-1.2B (favoring efficiency)
- **Depth vs Width**: Deeper, thinner architecture (40 layers vs Phi-2's 32 layers)

### 3. Training Efficiency
- Achieves 7B-13B model performance with 2.4B parameters
- Significantly reduced computational requirements
- Enables deployment on resource-constrained devices

## MiniCPM-V: Multimodal Extension

The latest **MiniCPM-Llama3-V 2.5** achieves:

1. **Strong Performance**: Outperforms GPT-4V-1106, Gemini Pro, and Claude 3 on OpenCompass benchmarks
2. **High-Resolution Vision**: 1.8M pixel perception at any aspect ratio
3. **Strong OCR**: Excellent text recognition capabilities
4. **Low Hallucination**: Trustworthy behavior with minimal false information
5. **Multilingual**: Support for 30+ languages
6. **Mobile Deployment**: Efficient operation on smartphones

## Significance

### Resource Efficiency
- Demonstrates that careful design can achieve large model performance with small models
- Reduces computational costs by orders of magnitude
- Enables on-device deployment

### Scaling Insights
- Challenges conventional wisdom about model size requirements
- Provides new scaling laws for small models
- Shows importance of training strategies over raw parameter count

### Practical Impact
- Makes advanced AI accessible on edge devices
- Reduces environmental impact of AI training
- Enables privacy-preserving on-device processing

## Availability

- Models publicly available for research and deployment
- Comprehensive documentation and implementation guides
- Active community and ongoing development

## Key Takeaways

1. **Size Isn't Everything**: Careful design can make small models competitive with large ones
2. **Training Innovation**: WSD scheduler enables efficient scaling studies
3. **Practical Deployment**: Models run efficiently on phones and edge devices
4. **Multimodal Success**: MiniCPM-V shows small models can handle vision tasks effectively

## Download

PDF available at: https://arxiv.org/pdf/2404.06395