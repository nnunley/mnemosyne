# Tokenizer Adaptation Strategy: Custom Tokenizer + Pretrained Weights

## Challenge
- SmolLM uses its own tokenizer (likely BPE-based, ~50k vocab)
- You want ByT5 tokenizer (384 tokens) or custom tokenizer
- Need to preserve SmolLM's language knowledge despite tokenizer mismatch

## Solution: Embedding Projection Layer

### Architecture

```python
class TokenizerAdaptedSEDD(nn.Module):
    def __init__(
        self,
        pretrained_model="HuggingFaceTB/SmolLM2-135M",
        target_tokenizer="google/byt5-small",
        hidden_size=768
    ):
        super().__init__()
        
        # Load pretrained model (for transformer weights)
        self.pretrained = AutoModel.from_pretrained(pretrained_model)
        pretrained_hidden = self.pretrained.config.hidden_size
        
        # Your custom tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(target_tokenizer)
        vocab_size = len(self.tokenizer)  # e.g., 384 for ByT5
        
        # New embedding layer for your tokenizer
        self.custom_embeddings = nn.Embedding(vocab_size, hidden_size)
        
        # Learned projection from your embeddings to pretrained space
        self.embedding_projection = nn.Sequential(
            nn.Linear(hidden_size, pretrained_hidden),
            nn.LayerNorm(pretrained_hidden),
            nn.GELU(),
            nn.Linear(pretrained_hidden, pretrained_hidden)
        )
        
        # Use pretrained transformer blocks
        self.transformer = self.pretrained.transformer  # or .encoder
        
        # Diffusion head works in your token space
        self.diffusion_head = nn.Linear(pretrained_hidden, vocab_size)
```

## Training Strategy

### Phase 1: Embedding Alignment (Week 1)
**Goal**: Learn mapping from your tokens to SmolLM's semantic space

```python
def train_embedding_alignment(model, smollm_tokenizer, your_tokenizer):
    # Create parallel corpus
    texts = load_training_texts()
    
    for text in texts:
        # Tokenize with both tokenizers
        smol_ids = smollm_tokenizer(text, return_tensors="pt")
        your_ids = your_tokenizer(text, return_tensors="pt")
        
        # Get SmolLM embeddings (frozen)
        with torch.no_grad():
            smol_embeddings = model.pretrained.embeddings(smol_ids)
            smol_hidden = model.pretrained.transformer(smol_embeddings)
        
        # Get your embeddings and project
        your_embeddings = model.custom_embeddings(your_ids)
        projected = model.embedding_projection(your_embeddings)
        
        # Align hidden states (not token-by-token due to different lengths)
        loss = semantic_alignment_loss(projected, smol_hidden)
        loss.backward()
```

### Phase 2: Diffusion Training (Week 2-3)
**Goal**: Train SEDD with aligned embeddings

```python
# Freeze embedding projection once aligned
for param in model.embedding_projection.parameters():
    param.requires_grad = False

# Train diffusion process
for batch in dataloader:
    # Tokenize with YOUR tokenizer
    tokens = your_tokenizer(batch['text'], return_tensors="pt")
    
    # Forward through your embeddings → projection → transformer
    embeddings = model.custom_embeddings(tokens)
    projected = model.embedding_projection(embeddings)
    hidden = model.transformer(projected)
    
    # Diffusion loss in YOUR token space
    score = model.diffusion_head(hidden)
    loss = sedd_loss(score, tokens)  # Uses your vocab size
```

## Advanced Techniques

### 1. Multi-Tokenizer Training
Train with multiple tokenizers simultaneously:

```python
class MultiTokenizerSEDD(nn.Module):
    def __init__(self, tokenizers, pretrained_model):
        super().__init__()
        
        # Embedding + projection for each tokenizer
        self.tokenizer_modules = nn.ModuleDict({
            name: TokenizerModule(tok, pretrained_hidden_size)
            for name, tok in tokenizers.items()
        })
        
        # Shared transformer (from pretrained)
        self.shared_transformer = pretrained_model.transformer
        
    def forward(self, text, tokenizer_name):
        # Use specified tokenizer's path
        module = self.tokenizer_modules[tokenizer_name]
        tokens = module.tokenizer(text)
        embeddings = module.embed_and_project(tokens)
        return self.shared_transformer(embeddings)
```

### 2. Vocabulary Mapping
For similar tokenizers, learn direct vocabulary mapping:

```python
class VocabularyMapper(nn.Module):
    def __init__(self, source_vocab_size, target_vocab_size):
        super().__init__()
        
        # Learnable mapping matrix
        self.vocab_map = nn.Parameter(
            torch.randn(source_vocab_size, target_vocab_size) * 0.01
        )
        
        # Temperature for soft mapping
        self.temperature = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, source_probs):
        # Soft vocabulary translation
        mapping_weights = F.softmax(self.vocab_map / self.temperature, dim=1)
        target_probs = torch.matmul(source_probs, mapping_weights)
        return target_probs
```

### 3. Byte-Level Bridge
Special handling for ByT5's byte-level tokenization:

```python
class ByteToSubwordBridge(nn.Module):
    """Maps byte sequences to subword-like representations"""
    
    def __init__(self, pretrained_hidden_size):
        super().__init__()
        
        # Convolutional layers to aggregate bytes into "pseudo-subwords"
        self.byte_cnn = nn.Sequential(
            nn.Conv1d(384, 512, kernel_size=3, padding=1),  # 3-byte context
            nn.GELU(),
            nn.Conv1d(512, 768, kernel_size=5, padding=2),  # 5-byte context
            nn.GELU(),
            nn.Conv1d(768, pretrained_hidden_size, kernel_size=1)
        )
        
        # Attention pooling to create variable-length "subwords"
        self.pooling_attention = nn.MultiheadAttention(
            pretrained_hidden_size, num_heads=8
        )
```

## Benefits of Custom Tokenizer

### 1. **Multilingual Support**
- ByT5: Works with ANY language/script
- No vocabulary limitations
- Better for non-English training

### 2. **Multimodal Ready**
- Bytes can represent images/audio
- Unified representation space
- Future-proof architecture

### 3. **Flexibility**
- Can switch tokenizers without retraining
- Mix different tokenization strategies
- Experiment with novel tokenizers

## Implementation Checklist

- [ ] Implement TokenizerAdaptedSEDD class
- [ ] Create embedding alignment training loop
- [ ] Test with ByT5 tokenizer on multilingual data
- [ ] Benchmark vs pure SmolLM tokenizer
- [ ] Try vocabulary mapping for similar tokenizers
- [ ] Implement byte-to-subword bridge for efficiency

## Expected Outcomes

1. **Best of Both**: SmolLM's language knowledge + your tokenizer's flexibility
2. **Training Efficiency**: Still faster than from-scratch (reusing transformer)
3. **Quality**: Slight degradation initially, recovers with fine-tuning
4. **Flexibility**: Can work with any tokenizer in the future

## Code Example

```python
# Initialize model with custom tokenizer
model = TokenizerAdaptedSEDD(
    pretrained_model="HuggingFaceTB/SmolLM2-135M",
    target_tokenizer="google/byt5-small",  # Your multilingual tokenizer
    hidden_size=768
)

# Train embedding alignment first
train_embedding_alignment(model, epochs=5)

# Then train SEDD with your tokenizer
train_sedd_with_custom_tokenizer(model, your_dataset)

# Generate with YOUR tokenizer
output = model.generate("Hello world", tokenizer="byt5")
```

This approach gives you the language understanding of SmolLM while using your preferred tokenization strategy!