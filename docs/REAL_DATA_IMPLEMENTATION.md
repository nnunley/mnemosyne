# Real Data Implementation Guide

## Overview

This guide provides implementation details for replacing synthetic data with real datasets in our Titans + ByteDance PMA training pipeline.

## Quick Start

### 1. Update Dependencies

Add to your training script requirements:
```python
# In runtimeEnvYAML or pip install
datasets>=2.14.0
tokenizers>=0.13.0
```

### 2. Replace Data Generator

Replace `StructuredDataGenerator` with real data loader:

```python
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

class RealDataLoader:
    def __init__(self, dataset_name="wikitext", dataset_config="wikitext-103-v1",
                 tokenizer_name="gpt2", max_length=256, batch_size=8):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length
        self.batch_size = batch_size

        # Load dataset
        self.dataset = load_dataset(dataset_name, dataset_config, split="train")

    def tokenize_function(self, examples):
        return self.tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

    def prepare_dataset(self):
        # Tokenize dataset
        tokenized = self.dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=self.dataset.column_names
        )
        tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
        return tokenized

    def get_dataloader(self):
        dataset = self.prepare_dataset()
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
```

### 3. Streaming for Large Datasets

For datasets too large to fit in memory:

```python
class StreamingDataLoader:
    def __init__(self, dataset_name="openwebtext", tokenizer_name="gpt2",
                 max_length=256, batch_size=8):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length
        self.batch_size = batch_size

        # Load in streaming mode
        self.dataset = load_dataset(
            dataset_name,
            split="train",
            streaming=True
        )

    def generate_batch(self, device):
        """Generate a single batch from streaming dataset"""
        batch_texts = []

        for example in self.dataset:
            batch_texts.append(example["text"])
            if len(batch_texts) == self.batch_size:
                break

        # Tokenize batch
        encoded = self.tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return encoded["input_ids"].to(device)
```

## Dataset Options

### 1. WikiText-103 (Recommended for Testing)
- **Size**: ~500MB
- **Quality**: High (Wikipedia articles)
- **Tokens**: ~100M
- **Load Time**: Fast

```python
data_loader = RealDataLoader(
    dataset_name="wikitext",
    dataset_config="wikitext-103-v1"
)
```

### 2. OpenWebText
- **Size**: ~40GB
- **Quality**: Good (Reddit links with 3+ karma)
- **Tokens**: ~8B
- **Load Time**: Slow (use streaming)

```python
data_loader = StreamingDataLoader(
    dataset_name="openwebtext"
)
```

### 3. The Pile (Subsets)
- **Size**: ~825GB total
- **Quality**: Mixed (diverse sources)
- **Tokens**: ~300B
- **Load Time**: Very slow (use specific subsets)

```python
# Use specific subset
data_loader = StreamingDataLoader(
    dataset_name="EleutherAI/pile",
    dataset_config="arxiv"  # or "github", "books3", etc.
)
```

### 4. C4 (Colossal Clean Crawled Corpus)
- **Size**: ~750GB
- **Quality**: Cleaned web text
- **Tokens**: ~180B
- **Load Time**: Very slow (use streaming)

```python
data_loader = StreamingDataLoader(
    dataset_name="c4",
    dataset_config="en"
)
```

## Integration with Existing Training

### Modify the Trainer

```python
class HybridTitansTrainer:
    def __init__(self, config: TitansConfig, device: str = "cuda:0"):
        # ... existing code ...

        # Replace data generator with real data loader
        if config.use_real_data:
            self.data_loader = RealDataLoader(
                dataset_name=config.dataset_name,
                batch_size=config.batch_size,
                max_length=config.sequence_length
            )
            self.dataloader = self.data_loader.get_dataloader()
            self.data_iter = iter(self.dataloader)
        else:
            self.data_generator = StructuredDataGenerator(config.vocab_size)

    def get_batch(self):
        """Get next batch from real data or synthetic generator"""
        if hasattr(self, 'data_loader'):
            try:
                batch = next(self.data_iter)
                return batch.to(self.device)
            except StopIteration:
                # Restart dataloader
                self.data_iter = iter(self.dataloader)
                batch = next(self.data_iter)
                return batch.to(self.device)
        else:
            return self.data_generator.generate_batch(
                self.config.batch_size,
                self.config.sequence_length,
                self.device
            )
```

## Configuration Updates

Add to `TitansConfig`:

```python
@dataclass
class TitansConfig:
    # ... existing fields ...
    use_real_data: bool = True
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-103-v1"
    tokenizer_name: str = "gpt2"
    streaming: bool = False
```

## Deployment Example

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: titans-real-data-config
  namespace: ray-cluster
data:
  train_real_data.py: |
    # ... training script with real data support ...

    config = TitansConfig(
        use_real_data=True,
        dataset_name="wikitext",
        dataset_config="wikitext-103-v1",
        batch_size=16,  # Increase for real data
        sequence_length=256,
        total_tokens=int(1e9),  # 1B tokens
        # ... other config ...
    )
```

## Performance Considerations

1. **Pre-tokenization**: Save tokenized datasets to disk for faster loading
2. **Caching**: Use HuggingFace's built-in caching (`.cache/huggingface/`)
3. **Sharding**: For distributed training, use `split_dataset_by_node()`
4. **Memory**: Monitor RAM usage, especially with large datasets
5. **Disk Space**: Ensure sufficient space for dataset downloads

## Expected Improvements

With real data, expect:
- **Loss**: 2.5-4.0 range (vs 6.7-8.4 with synthetic)
- **Perplexity**: 10-50 (vs 800-4000 with synthetic)
- **Training Time**: Slightly longer due to data loading
- **Model Quality**: Significantly better language understanding

## Next Steps

1. Start with WikiText-103 for validation
2. Move to OpenWebText for serious training
3. Consider The Pile subsets for domain-specific models
4. Implement data preprocessing pipeline for custom datasets
