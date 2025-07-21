# HLLM: Enhancing Sequential Recommendations via Hierarchical Large Language Models for Item and User Modeling

**Authors**: Junyi Chen, Lu Chi, Bingyue Peng, Zehuan Yuan  
**Organization**: ByteDance  
**ArXiv**: 2409.12740  
**Date**: September 19, 2024  
**URL**: https://arxiv.org/abs/2409.12740  
**Code**: https://github.com/bytedance/HLLM

## Abstract

Large Language Models (LLMs) have achieved remarkable success in various fields, prompting exploration into their potential for sequential recommendations. However, recent approaches face the same challenges as traditional sequential models: (1) treating user behavior sequences as mere ordered item lists without leveraging rich item content, (2) employing single-tier architectures that model users and items within the same feature space, and (3) suffering from the problem of over-smoothing.

## Key Innovation

HLLM introduces a novel hierarchical two-tier architecture for sequential recommendations:

### Two-Tier Architecture
1. **Item LLM**: Extracts rich content features from detailed text descriptions of items
2. **User LLM**: Utilizes these features to predict users' future interests based on their interaction history

This hierarchical approach separates item feature extraction from user behavior modeling, allowing for more specialized and effective processing at each level.

## Technical Approach

### Item Feature Extraction
- A special token is appended to the end of the detailed textual description of each item
- This augmented description is input into the Item LLM
- The output corresponding to the special token is used as the item feature
- Transforms extensive item descriptions into concise embeddings

### Efficiency Advantages
- Reduces behavior sequence length to that of ID-based models
- Significantly lowers computational complexity compared to other text-based LLM recommendation models
- Achieves excellent training efficiency - can surpass ID-based models with only a small amount of training data

## Performance Results

### Datasets
Evaluated on two large-scale datasets:
- **PixelRec**: Available in 200K, 1M, and 8M versions
- **Amazon Reviews**: Standard recommendation benchmark

### Results
- Achieves **state-of-the-art performance**, outperforming traditional ID-based models by a wide margin
- Demonstrates **excellent scalability** with configurations up to 7B parameters for both item and user modeling
- Validated through **real-world online A/B testing**, confirming practical applicability

## Key Research Contributions

The paper addresses three critical questions:

1. **Value of Pre-trained Weights**: Demonstrates that LLM pre-trained weights, which encapsulate world knowledge, are beneficial even when not used in conventional text generation tasks

2. **Necessity of Fine-tuning**: Shows that fine-tuning is essential for recommendation tasks to adapt the general knowledge to specific domain requirements

3. **Scalability in Recommendations**: Confirms that LLMs exhibit similar scalability benefits in recommendation systems as in other domains

## Implementation Details

- Uses **DeepSpeed** for distributed training by default
- Supports multiple datasets with provided preprocessing scripts
- Offers fine-tuned HLLM models for evaluation
- Available as open-source on GitHub

## Significance

HLLM represents a significant advancement in applying LLMs to recommendation systems by:
- Leveraging the rich semantic understanding of LLMs for item representation
- Introducing a hierarchical architecture that better separates concerns
- Achieving superior performance while maintaining computational efficiency
- Demonstrating that world knowledge embedded in LLMs is valuable for recommendations

## Download

PDF available at: https://arxiv.org/pdf/2409.12740