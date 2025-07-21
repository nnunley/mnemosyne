# Mnemosyne: SEDD + Titans Integration Quick Start

## What is Mnemosyne?

Mnemosyne combines:
- **SEDD**: Score Entropy Discrete Diffusion for high-quality text generation
- **Titans**: Memory that learns while generating text
- **Mercury**: Ultra-fast parallel token generation

This creates a model that generates high-quality text quickly while maintaining long-term context through adaptive memory.

## Key Concepts (30 seconds)

1. **Memory**: Stores important information from earlier in the document
2. **Surprise**: Determines what's worth remembering (high surprise = remember it)
3. **Test-Time Learning**: The model improves while you use it

## Quick Setup (2 minutes)

```python
from src.models.mnemosyne_model import MnemosyneDiffusionLM
from src.config.mnemosyne_presets import PRESETS

# Choose a preset based on your needs
model = MnemosyneDiffusionLM(PRESETS.BALANCED)

# Generate text with memory
output = model.generate(
    prompt="Once upon a time...",
    max_length=10000,
    use_memory=True
)
```

## Preset Configurations

| Preset | Memory Size | Speed | Use Case |
|--------|------------|-------|----------|
| `FAST` | 10K slots | Fast | Quick experiments, short texts |
| `BALANCED` | 100K slots | Medium | General use, documents < 100K tokens |
| `ACCURATE` | 2M slots | Slower | Long documents, research |

## Core Components

```
Input Text → Surprise Detection → Memory Storage → Generation
     ↑                                    ↓
     ←────────── Memory Retrieval ←───────
```

## Basic Example

```python
# Initialize with balanced settings
model = MnemosyneDiffusionLM(PRESETS.BALANCED)

# Process a long document
document = "Chapter 1: The Beginning..." # Your long text

# The model will:
# 1. Read the text
# 2. Store surprising/important information
# 3. Use stored memories for better generation

response = model.continue_text(
    document,
    additional_tokens=1000
)
```

## Key Parameters (Only What Matters)

```python
config = MnemosyneConfig(
    # Memory
    memory_capacity=100_000,      # How many things to remember
    surprise_threshold=0.5,       # What's surprising enough to store

    # Performance
    attention_window=4096,        # Local context size
    batch_size=32,               # Processing batch size

    # Quality
    integration_method="MAG",     # How memory affects generation
)
```

## When to Use Titans

✅ **Good for:**
- Long documents (books, reports)
- Text that references earlier content
- Maintaining consistency over long generations

❌ **Not needed for:**
- Short texts (< 1000 tokens)
- One-off generations
- Simple completions

## Monitoring Memory

```python
# Check what the model remembers
stats = model.get_memory_stats()
print(f"Memory usage: {stats['usage_percent']:.1f}%")
print(f"Important memories: {stats['high_importance_count']}")
```

## Next Steps

1. Try the [example scripts](../examples/)
2. Read about [advanced configuration](./mnemosyne_augmented_diffusion_design.md)
3. Run [benchmarks](../src/evaluation/) on your data

---

**Remember**: Titans shines on long, coherent text generation where maintaining context matters.
