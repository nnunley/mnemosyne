# ByteScale: Efficient Scaling of LLM Training with a 2048K Context Length on More Than 12,000 GPUs

**Authors**: Hao Ge and 8 others from ByteDance  
**ArXiv**: 2502.21231  
**Date**: 2025  
**Organization**: ByteDance  
**URL**: https://arxiv.org/abs/2502.21231

## Abstract

ByteScale is an efficient, flexible, and scalable LLM training framework for large-scale mixed training of long and short sequences. Current training frameworks predominantly treat sequences as homogeneous data and establish static communication groups, which causes redundant communication and imbalanced computation when handling the varying-length sequences common in real-world datasets.

## Key Innovations

### 1. Hybrid Data Parallelism (HDP)
A novel parallelism strategy that unifies the inter- and intra-data partitioning with a dynamic mesh design, adapting to heterogeneous sequence lengths.

### 2. Communication Optimizer
- Eliminates redundant communication for short sequences through data-aware sharding and dynamic communication
- Compresses communication costs for long sequences via selective offloading

### 3. Balance Scheduler
Mitigates imbalanced computation through parallelism-aware data assignment.

## Problem Addressed

Real-world LLM training datasets exhibit highly skewed distributions in sequence lengths:
- In production datasets, ~80% of samples are ≤4K tokens, while only 0.05% reach 2M tokens
- However, those 0.05% of long samples contribute 12.1% of total tokens
- The 1% longest samples (≥128K) contribute 44.3% of tokens

This heterogeneity creates significant inefficiencies in static mesh architectures.

## Performance Results

- **Scale**: Successfully tested on 7B to 141B parameter models
- **Context Length**: Supports 256K to 2048K token sequences
- **Cluster Size**: Deployed on production clusters with 12,000+ GPUs
- **Performance Gain**: Up to 7.89x improvement over state-of-the-art training systems

## Technical Approach

ByteScale addresses the challenge through:
1. Dynamic mesh design replacing static communication groups
2. Data-aware sharding to reduce communication overhead
3. Selective offloading for long sequences
4. Computation balancing across heterogeneous sequence lengths

## Significance

This work represents a major advancement in handling the mixture of short and long sequences common in real-world datasets, achieving substantial performance improvements while maintaining training stability at massive scale.

## Download

PDF available at: https://arxiv.org/pdf/2502.21231