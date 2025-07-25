# Tokenizer Comparison for Stage 2

## Overview

The choice of tokenizer significantly impacts the model's capabilities, especially for multilingual support. Here's a comparison of options:

## Tokenizer Options

### 1. **GPT-2 Tokenizer** (Current in stage2-real-data-fixed.yaml)
- **Vocab Size**: 50,257
- **Languages**: Primarily English
- **Pros**:
  - Well-tested and stable
  - Excellent for English text
  - Small vocabulary = faster training
  - Compatible with lots of existing code
- **Cons**:
  - Poor multilingual support
  - Inefficient for non-Latin scripts
  - Limited code understanding

### 2. **XLM-RoBERTa Tokenizer** (Recommended for multilingual)
- **Vocab Size**: 250,002
- **Languages**: 100 languages
- **Pros**:
  - Excellent multilingual coverage
  - Balanced representation across languages
  - Good for cross-lingual transfer
  - Includes programming tokens
- **Cons**:
  - Larger vocabulary = slower training
  - More memory usage
  - Slightly less efficient for pure English

### 3. **mT5 Tokenizer**
- **Vocab Size**: 250,112
- **Languages**: 101 languages
- **Pros**:
  - Google's multilingual tokenizer
  - Good for generative tasks
  - Handles code well
- **Cons**:
  - Very large vocabulary
  - Designed for encoder-decoder models

### 4. **mBART Tokenizer**
- **Vocab Size**: 250,027
- **Languages**: 50 languages
- **Pros**:
  - Facebook's multilingual tokenizer
  - Good balance of languages
  - Efficient subword encoding
- **Cons**:
  - Fewer languages than XLM-R
  - Primarily for translation tasks

### 5. **Custom Tokenizer** (Future option)
- **Vocab Size**: Configurable (e.g., 100K)
- **Languages**: Based on training data
- **Pros**:
  - Optimized for specific use case
  - Can balance languages as needed
  - Include domain-specific tokens
- **Cons**:
  - Requires training from scratch
  - No pre-trained models to leverage

## Performance Comparison

| Tokenizer | English PPL | Multilingual PPL | Training Speed | Memory Usage |
|-----------|------------|------------------|----------------|--------------|
| GPT-2 | Best (10-30) | Poor (100+) | Fastest | Lowest |
| XLM-RoBERTa | Good (15-40) | Best (20-50) | Moderate | High |
| mT5 | Good (15-40) | Best (20-50) | Slow | Highest |
| mBART | Good (20-45) | Good (30-60) | Moderate | High |

## Top Recommendations for Generic Multilingual

### 1. **ByT5 (Byte-level)** - Best Universal Choice
```python
tokenizer_name = "google/byt5-small"
```
- **Why**: Works for ANY language (byte-level)
- **Pros**: Truly universal, no language left behind
- **Cons**: Longer sequences, slightly slower

### 2. **mBART-50** - Production Ready
```python
tokenizer_name = "facebook/mbart-large-50-many-to-many-mmt"
```
- **Why**: Optimized for 50 languages, battle-tested
- **Pros**: Efficient, proven in production
- **Cons**: Limited to 50 languages

### 3. **XLM-RoBERTa** - Academic Gold Standard
```python
tokenizer_name = "xlm-roberta-base"
```
- **Why**: Most research uses this, 100 languages
- **Pros**: Well-studied, good coverage
- **Cons**: Larger vocabulary

### 4. **mT5** - Google's Multilingual
```python
tokenizer_name = "google/mt5-base"
```
- **Why**: Google's generative multilingual tokenizer
- **Pros**: 101 languages, good for generation
- **Cons**: Very large vocabulary

## Quick Deploy

### English-Only (Fast)
```bash
kubectl apply -f k8s/stages/stage2-real-data-fixed.yaml
```

### Generic Multilingual (Universal)
```bash
kubectl apply -f k8s/stages/stage2-generic-multilingual.yaml
```

### For Production
Consider a two-stage approach:
1. Train with GPT-2 for fast iteration and testing
2. Switch to XLM-RoBERTa for final multilingual model

## Implementation Differences

### GPT-2 Implementation
```python
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
config.vocab_size = 50257
# Fast training, English-focused
```

### XLM-RoBERTa Implementation
```python
tokenizer = XLMRobertaTokenizer.from_pretrained('xlm-roberta-base')
config.vocab_size = 250002
# Slower training, truly multilingual
```

## Memory Requirements

| Tokenizer | Embedding Layer Size | Total Model Params | GPU Memory |
|-----------|---------------------|-------------------|------------|
| GPT-2 | 38.5M | ~124M | 8-12GB |
| XLM-RoBERTa | 192M | ~280M | 16-24GB |

## Dataset Considerations

### With GPT-2
- WikiText-103 (English)
- OpenWebText (English)
- BookCorpus (English)

### With XLM-RoBERTa
- Wikipedia (100 languages)
- CommonCrawl (multilingual)
- GitHub Code (all languages)
- mC4 (multilingual C4)

## Migration Path

If starting with GPT-2 and moving to multilingual:

1. **Stage 2a**: Train with GPT-2 tokenizer on English data
2. **Stage 2b**: Fine-tune with XLM-RoBERTa on multilingual data
3. **Vocabulary Expansion**: Use techniques like:
   - Vocabulary adaptation
   - Embedding initialization from GPT-2
   - Gradual vocabulary growth

## Code Changes Required

### Model Architecture
The model architecture remains the same, only the vocabulary size changes:
```python
# GPT-2
self.token_embedding = nn.Embedding(50257, hidden_size)

# XLM-RoBERTa
self.token_embedding = nn.Embedding(250002, hidden_size)
```

### Training Time Impact
- GPT-2: ~1-2 hours for WikiText-103
- XLM-RoBERTa: ~3-4 hours for multilingual Wikipedia subset

## Conclusion

The choice depends on your requirements:
- **Speed & English focus**: Use GPT-2 tokenizer
- **Multilingual support**: Use XLM-RoBERTa tokenizer
- **Best of both**: Train with GPT-2 first, then expand to multilingual

Both implementations are ready to use:
```bash
# English-focused (faster)
kubectl apply -f k8s/stages/stage2-real-data-fixed.yaml

# Multilingual (comprehensive)
kubectl apply -f k8s/stages/stage2-multilingual.yaml
```
