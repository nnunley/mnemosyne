# Seed-Thinking-v1.5: Advancing Superb Reasoning Models with Reinforcement Learning

**Authors**: ByteDance Seed Team  
**Organization**: ByteDance  
**ArXiv**: 2504.13914  
**Date**: 2025  
**URL**: https://arxiv.org/abs/2504.13914  
**GitHub**: https://github.com/ByteDance-Seed/Seed-Thinking-v1.5

## Abstract

Seed-Thinking-v1.5 is a new reasoning model developed by ByteDance that achieves strong performance in both reasoning and non-reasoning tasks. The model is capable of reasoning through thinking before responding, resulting in improved performance on a wide range of benchmarks. Unlike other state-of-the-art reasoning models, Seed-Thinking-v1.5 uses a Mixture-of-Experts (MoE) architecture with relatively small size, featuring 20B activated and 200B total parameters.

## Key Performance Metrics

### Mathematical Reasoning
- **AIME 2024**: 86.7 (matching OpenAI's o3-mini-high)
- **Codeforces**: 55.0
- **GPQA**: 77.3

### Broader Applicability
- Surpasses DeepSeek R1 by **8% win rate** on non-reasoning tasks
- Demonstrates excellent performance across STEM, coding, and general tasks

## Technical Architecture

### Model Design
- **Architecture**: Mixture-of-Experts (MoE)
- **Parameters**: 20B activated, 200B total
- **Key Feature**: Relatively small size compared to other reasoning models while maintaining competitive performance

### Training Pipeline
- **Supervised Fine-tuning**: 400,000 samples
- **Reinforcement Learning**: Custom algorithms for stability and performance

## Reinforcement Learning Innovations

### Custom RL Algorithms

1. **VAPO (Value Aware Policy Optimization)**
   - Actor-Critic framework
   - Addresses training instability
   - Value-aware optimization for better convergence

2. **DAPO (Dynamic Advantage Policy Optimization)**
   - Policy Gradient framework
   - Dynamic advantage estimation
   - Improved training stability

### Evaluation Framework

ByteDance developed innovative evaluation methods:
- **Seed Verifiers**: Evaluate intermediate reasoning steps
- **Seed Thinking Verifiers**: Assess overall output quality
- Enables more accurate reward signals for RL training

## Next-Generation Post-Training

The paper introduces advanced post-training techniques:
- Synthetic data generation with controllable parameters
- Configurable logical puzzle difficulty
- Structured approach to reasoning enhancement
- Focus on training efficiency and scalability

## Related ByteDance RL Research (2025)

1. **DAPO**: An open-source LLM reinforcement learning system at scale
2. **Data Scaling**: Exploring trends and effects in RLHF
3. **Unified Framework**: Bridging generative reward modeling and policy optimization

## Significance

Seed-Thinking-v1.5 represents several important advances:

1. **Efficiency**: Achieves top-tier performance with smaller model size
2. **Stability**: Novel RL algorithms address common training instabilities
3. **Versatility**: Strong performance on both reasoning and non-reasoning tasks
4. **Innovation**: Introduces new evaluation and training methodologies

## Availability

- **Technical Report**: Publicly available
- **API Access**: Available via Volcano Engine starting April 17
- **Open Source**: Code and documentation on GitHub

## Key Takeaways

This work demonstrates ByteDance's significant contribution to reasoning-focused AI models through:
- Innovative reinforcement learning techniques
- Efficient model architectures
- Comprehensive evaluation frameworks
- Focus on practical deployment and scalability

The success of Seed-Thinking-v1.5 highlights the potential of well-designed RL approaches to enhance logical reasoning capabilities in language models.

## Download

PDF available at: https://arxiv.org/pdf/2504.13914