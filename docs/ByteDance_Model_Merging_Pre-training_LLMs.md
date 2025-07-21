# Model Merging in Pre-training of Large Language Models

**Authors**: Yunshui Li and 25 others  
**ArXiv**: 2505.12082  
**Date**: May 2025  
**URL**: https://arxiv.org/abs/2505.12082

## Abstract

Model merging has emerged as a promising technique for enhancing large language models, though its application in large-scale pre-training remains relatively unexplored. In this paper, we present a comprehensive investigation of model merging techniques during the pre-training process.

## Key Contributions

1. **Extensive Experiments**: Through experiments with both dense and Mixture-of-Experts (MoE) architectures ranging from millions to over 100 billion parameters, we demonstrate that merging checkpoints trained with constant learning rates not only achieves significant performance improvements but also enables accurate prediction of annealing behavior.

2. **Cost Efficiency**: These improvements lead to both more efficient model development and significantly lower training costs.

3. **Detailed Analysis**: Our detailed ablation studies on merging strategies and hyperparameters provide new insights into the underlying mechanisms while uncovering novel applications.

4. **Practical Guidelines**: Through comprehensive experimental analysis, we offer the open-source community practical pre-training guidelines for effective model merging.

## Significance

This work addresses a gap in the field by focusing on model merging during pre-training rather than just fine-tuning, potentially offering significant efficiency gains for large-scale model development.

## Download

PDF available at: https://arxiv.org/pdf/2505.12082