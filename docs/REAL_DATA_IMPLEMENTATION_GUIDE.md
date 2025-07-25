# Real Data Implementation Guide

## Overview

This guide explains how to properly implement real data loading for the diffusion model training pipeline. The lack of real data is currently the biggest bottleneck causing high loss (6.7-8.4 instead of expected 2.5-4.0).

## Key Changes Made to Stage 2

### 1. **GPU Support Added**
```yaml
runtimeClassName: nvidia  # CRITICAL: Without this, no GPU!
resources:
  requests:
    nvidia.com/gpu: 1
```

### 2. **Real Tokenizer (GPT-2)**
- Replaced custom tokenizer with standard GPT-2 tokenizer
- Vocabulary size: 50,257 tokens
- Proper padding and special tokens

### 3. **HuggingFace Datasets Integration**
```python
from datasets import load_dataset

dataset = load_dataset(
    'wikitext',
    'wikitext-103-v1',
    cache_dir='/fast/huggingface',
    split='train'
)
```

### 4. **Efficient Data Loading**
- Uses `/fast` directory for caching (persists across runs)
- DataLoader with pin_memory for GPU transfer
- Batch tokenization for efficiency

### 5. **Mixed Precision Training**
```python
scaler = torch.cuda.amp.GradScaler()
with torch.cuda.amp.autocast():
    outputs = model(**batch)
```

### 6. **MLflow Integration**
- Tracks loss, perplexity, learning rate
- GPU memory usage monitoring
- Sample generation logging

## Available Datasets

### 1. **WikiText-103** (Recommended Start)
- Size: ~500MB
- Tokens: ~103M
- Quality: High (Wikipedia articles)
- Good for initial validation

### 2. **OpenWebText** (Next Step)
- Size: ~40GB
- Tokens: ~8B
- Quality: Web text (GPT-2 training data recreation)
- Use for production training

### 3. **The Pile** (Advanced)
- Size: ~825GB
- Tokens: ~260B
- Quality: Diverse sources
- Subset options available

### 4. **RedPajama** (Large Scale)
- Size: ~5TB
- Tokens: ~1.2T
- Quality: LLaMA training data recreation
- Use streaming for efficiency

## Implementation Steps

### 1. Test Stage 2 Setup
```bash
# Quick validation (5 minutes)
kubectl apply -f k8s/stages/stage2-real-data-test.yaml
kubectl logs -f job/stage2-real-data-test -n ray-cluster
```

### 2. Run Full Stage 2 Training
```bash
# Full WikiText-103 training (1-2 hours on GPU)
kubectl apply -f k8s/stages/stage2-real-data-fixed.yaml
kubectl logs -f job/stage2-real-data-training -n ray-cluster
```

### 3. Monitor Progress
- Check MLflow: http://<gpu-host>:30500
- Expected loss: 2.5-4.0 (vs 6.7-8.4 with synthetic)
- Expected perplexity: 12-55 (vs 800+ with synthetic)

### 4. Scale to Larger Datasets
```python
# For OpenWebText
dataset = load_dataset(
    'openwebtext',
    cache_dir='/fast/huggingface',
    split='train',
    streaming=True  # For large datasets
)
```

## Memory Management

### GPU Memory Requirements
- WikiText-103: 8-12GB GPU memory
- OpenWebText: 16-24GB GPU memory
- The Pile: 24GB+ GPU memory

### Optimization Strategies
1. **Gradient Accumulation**: Simulate larger batches
2. **Mixed Precision**: 50% memory savings
3. **Gradient Checkpointing**: Trade compute for memory
4. **Dataset Streaming**: Process data on-the-fly

## Common Issues

### 1. Out of Memory
```python
# Reduce batch size
config.batch_size = 4  # or even 2

# Enable gradient checkpointing
model.gradient_checkpointing_enable()
```

### 2. Slow Data Loading
```python
# Increase workers
DataLoader(dataset, num_workers=4)

# Pre-tokenize dataset
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    num_proc=4  # Parallel processing
)
```

### 3. High Perplexity
- Check tokenizer compatibility
- Verify data preprocessing
- Ensure proper loss masking (padding tokens)

## Integration with Other Stages

### Stage 1 → Stage 2
- Stage 1 provides initial weights
- Stage 2 fine-tunes on real data
- Transfer learning improves convergence

### Stage 2 → Stage 3+
- Stage 2 checkpoint becomes base model
- All subsequent stages use real data
- No more synthetic data after Stage 2

## Validation Metrics

### Expected Improvements
| Metric | Synthetic Data | Real Data | Improvement |
|--------|---------------|-----------|-------------|
| Loss | 6.7-8.4 | 2.5-4.0 | 62.5% ↓ |
| Perplexity | 800+ | 12-55 | 94%+ ↓ |
| Coherence | Poor | Good | Qualitative |
| Training Speed | Fast | Moderate | Worth it |

### Sample Generations
- **Synthetic**: Random tokens, no coherence
- **Real Data**: Grammatical sentences, logical flow

## Next Steps

1. **Immediate**: Deploy stage2-real-data-test.yaml
2. **Today**: Run full Stage 2 with WikiText-103
3. **This Week**: Validate full 10-stage pipeline
4. **Next Week**: Scale to OpenWebText

## Code Examples

### Loading Custom Dataset
```python
# Load from local files
from datasets import Dataset
import pandas as pd

df = pd.read_csv('my_data.csv')
dataset = Dataset.from_pandas(df)
```

### Streaming Large Datasets
```python
# Stream to avoid loading all in memory
dataset = load_dataset(
    'c4', 'en',
    streaming=True,
    split='train'
)

# Create streaming dataloader
dataloader = DataLoader(
    dataset,
    batch_size=8,
    collate_fn=lambda x: tokenizer(x['text'], ...)
)
```

### Multi-GPU Data Parallel
```python
# For both RTX 4070 Ti + RTX 3090
model = nn.DataParallel(model, device_ids=[0, 1])
```

## Conclusion

Real data is the key to unlocking the model's potential. The synthetic data was useful for initial development but creates an artificial ceiling on model quality. With this implementation, we should see:

1. **10x perplexity reduction** (800+ → 12-55)
2. **Coherent text generation** (finally!)
3. **Meaningful benchmarks** (can measure against GPT-2)
4. **Transfer learning benefits** (each stage improves)

Start with the test deployment, then run full Stage 2 training. The improvement will be immediate and dramatic!
