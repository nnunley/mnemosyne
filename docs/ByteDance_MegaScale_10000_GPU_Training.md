# MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs

**Authors**: Ziheng Jiang, Haibin Lin, Yinmin Zhong, Qi Huang, Yangrui Chen, Zhi Zhang, Yanghua Peng, Xiang Li, Cong Xie, Shibiao Nong, Yulu Jia, Sun He, Hongmin Chen, Zhihao Bai, Qi Hou, Shipeng Yan, Ding Zhou, Yiyao Sheng, Zhuo Jiang, Haohan Xu, Haoran Wei, Zhang Zhang, Pengfei Nie, Leqi Zou, Sida Zhao, Liang Xiang, Zherui Liu, Zhe Li, Xiaoying Jia, Jianxi Ye, Xin Jin, and Xin Liu  
**Organization**: ByteDance  
**ArXiv**: 2402.15627  
**Date**: February 2024  
**Published**: NSDI 2024  
**URL**: https://arxiv.org/abs/2402.15627

## Abstract

MegaScale is a production system for training large language models (LLMs) at the scale of more than 10,000 GPUs. Training LLMs at this scale brings unprecedented challenges to training efficiency and stability. We take a full-stack approach that co-designs the algorithmic and system components across model block and optimizer design, computation and communication overlapping, operator optimization, data pipeline, and network performance tuning.

## Key Achievements

### Performance
- **55.2% Model FLOPs Utilization (MFU)** when training a 175B LLM model on 12,288 GPUs
- **1.34x improvement** over Megatron-LM
- Maintains high efficiency throughout extended training runs

### Scale
- Successfully deployed in production with **10,000+ GPUs**
- Handles models from **billions to hundreds of billions** of parameters
- Demonstrates unprecedented scale in industrial LLM training

## Technical Approach

### Full-Stack Co-Design
MegaScale employs a comprehensive approach covering:
1. **Model Architecture**: Optimized model blocks and optimizer design
2. **System Level**: Computation and communication overlapping
3. **Operator Optimization**: Fine-tuned operators for efficiency
4. **Data Pipeline**: Optimized data loading and preprocessing
5. **Network Tuning**: Performance optimization for large-scale communication

### Two Core Principles

1. **Algorithm-System Co-Design**: Joint optimization of algorithmic choices and system implementation for maximum efficiency

2. **In-Depth Observability**: Comprehensive monitoring and diagnostic tools to identify and address issues that only emerge at massive scale

## Stability and Production Readiness

### Challenge
Maintaining high efficiency throughout the training process (stability) is crucial for production systems given the long duration of LLM training jobs. Many hard stability issues only emerge at large scale.

### Solution
MegaScale developed:
- Diagnostic tools to monitor system components deep in the stack
- Root cause identification mechanisms
- Effective fault tolerance techniques
- Straggler mitigation strategies

## Company Context

As a company serving billions of users, ByteDance has been aggressively integrating AI into their products, with LLMs as a high priority to shape the future of their products. MegaScale represents their production-grade solution to train these models at unprecedented scale.

## Significance

MegaScale demonstrates that it's possible to maintain high training efficiency (>55% MFU) even at the scale of 10,000+ GPUs, addressing both the efficiency and stability challenges that emerge at such massive scales. This work provides valuable insights for the community on building production-grade LLM training systems.

## Download

PDF available at: https://arxiv.org/pdf/2402.15627