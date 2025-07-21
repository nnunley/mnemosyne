# Classification Done Right for Vision-Language Pre-Training (SuperClass)

**Authors**: Zilong Huang, Qinghao Ye, Bingyi Kang, Jiashi Feng, Haoqi Fan  
**Organization**: ByteDance Research  
**ArXiv**: 2411.03313  
**Date**: November 2024  
**Published**: NeurIPS 2024  
**URL**: https://arxiv.org/abs/2411.03313  
**Code**: https://github.com/x-cls/superclass

## Abstract

We introduce SuperClass, a super simple classification method for vision-language pre-training on image-text data. Unlike its contrastive counterpart CLIP which contrasts with a text encoder, SuperClass directly utilizes tokenized raw text as supervised classification labels, without the need for additional text filtering or selection. Due to the absence of text encoding as contrastive target, SuperClass does not require a text encoder and does not need to maintain a large batch size as CLIP does.

## Key Innovation

SuperClass represents a fundamental shift in vision-language pre-training by replacing contrastive learning with direct classification:

### Core Differences from CLIP
- **No Text Encoder**: Eliminates the need for a separate text encoder
- **Direct Classification**: Uses raw word tokens as classification targets
- **Small Batch Size**: No need for large batches required by contrastive methods
- **No Preprocessing**: No filtering or removal of stopwords needed

## Technical Approach

### Simplicity as a Feature
1. **Raw Token Supervision**: Directly uses tokenized text as labels
2. **No Hand-crafted Preprocessing**: Works with unfiltered, raw text
3. **Straightforward Architecture**: Vision encoder + classification head only

### Training Efficiency
- Reduced memory requirements (no text encoder)
- Smaller batch sizes feasible
- Simpler optimization landscape

## Performance Results

### Scale
- Trained on **Datacomp-1B** dataset
- **13 billion** seen samples
- **1 billion** unique text-image pairs

### Benchmarks
When pretrained on the same datasets with equal samples, SuperClass:
- **Dominantly outperforms** contrastive counterparts
- Excels in **vision-only tasks**
- Strong performance on **vision & language** scenarios
- Matches or exceeds CLIP performance across various benchmarks

## Key Advantages

1. **Architectural Simplicity**: Removes complexity of dual-encoder design
2. **Computational Efficiency**: Lower memory and compute requirements
3. **Training Stability**: Simpler optimization without contrastive objectives
4. **Flexibility**: Easier to adapt and modify for specific use cases

## Significance

SuperClass challenges the dominant paradigm in vision-language pre-training by showing that:

1. **Contrastive learning is not necessary** for strong vision-language representations
2. **Simple classification** can achieve comparable or better results
3. **Text encoders may be redundant** for many vision-language tasks
4. **Efficiency gains** are possible without sacrificing performance

## Broader Impact

This work has important implications for:
- **Resource-constrained settings**: Lower computational requirements
- **Research accessibility**: Simpler methods easier to reproduce
- **Industrial deployment**: Reduced model complexity and size
- **Future directions**: Opens new avenues for vision-language research

## Implementation

The authors provide:
- Open-source code at GitHub
- Pre-trained models for evaluation
- Comprehensive evaluation protocols
- Clear implementation guidelines

## Conclusion

SuperClass demonstrates that vision-language pre-training can be dramatically simplified while maintaining or improving performance. This work challenges assumptions about the necessity of contrastive learning and dual-encoder architectures, potentially changing how we approach multimodal pre-training.

## Download

PDF available at: https://arxiv.org/pdf/2411.03313