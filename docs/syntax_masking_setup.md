# Syntax-Aware Masking Setup Guide

## Overview

The Mercury diffusion model supports syntax-aware masking using [tree-sitter](https://tree-sitter.github.io/tree-sitter/) parsers for multiple programming languages. This guide explains how to install and configure language support.

## Quick Start

### Basic Installation

The core dependencies are included in the main project:

```bash
# Install with basic Python support
pip install -e .
```

This includes:
- `tree-sitter>=0.23.2` - Core parsing library
- `tree-sitter-python>=0.23.6` - Python language support

### Additional Language Support

Install additional language parsers as needed:

```bash
# JavaScript support
pip install tree-sitter-javascript

# Java support
pip install tree-sitter-java

# All supported languages
pip install tree-sitter-javascript tree-sitter-java
```

## Supported Languages

| Language   | Parser Package         | Status | Notes |
|------------|------------------------|--------|-------|
| Python     | `tree-sitter-python`   | ✅ Core | Included by default |
| JavaScript | `tree-sitter-javascript` | 🔧 Optional | Install separately |
| Java       | `tree-sitter-java`     | 🔧 Optional | Install separately |

## Configuration

### Default Configuration

The system automatically detects available parsers:

```python
from src.models.syntax_aware_masking import CodeAwareMasking
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
masker = CodeAwareMasking(tokenizer)
# Auto-detects: Python (✅), JavaScript (❌), Java (❌)
```

### Custom Language Selection

Specify only the languages you need:

```python
from src.models.syntax_aware_masking import CodeAwareMasking

# Only use Python and JavaScript
masker = CodeAwareMasking(tokenizer, languages=["python", "javascript"])
```

### Advanced Configuration

Use the configuration class for full control:

```python
from src.config import SyntaxMaskingConfig
from src.models.syntax_aware_masking import CodeAwareMasking

# Create custom configuration
config = SyntaxMaskingConfig(
    default_languages=["python"],  # Only attempt Python
    default_mask_ratio=0.2,        # Higher masking ratio
    log_level="DEBUG",             # Verbose logging
    log_language_availability=True # Log parser status
)

masker = CodeAwareMasking(tokenizer, config=config)
```

## Troubleshooting

### Common Issues

**ImportError: tree-sitter-{language} not available**
```bash
# Solution: Install the missing parser
pip install tree-sitter-{language}
```

**No parsers available warning**
```python
# Check what's installed
from src.models.syntax_aware_masking import CodeAwareMasking
masker = CodeAwareMasking(tokenizer, languages=["python"])
```

**Silent language skipping**
```python
# Enable debug logging to see why languages are skipped
from src.config import SyntaxMaskingConfig

config = SyntaxMaskingConfig(log_level="DEBUG")
masker = CodeAwareMasking(tokenizer, config=config)
```

### Verification

Check which languages are actually available:

```python
# After initialization
print(f"Available languages: {list(masker.mask_generators.keys())}")

# Test masking
import torch
tokens = torch.randint(0, 1000, (2, 50))
masked, info = masker.mask_batch(tokens, language="python")
print(f"Masked {info['masked_tokens']} tokens")
```

## Performance Notes

### Memory Usage

Each parser loads ~1-5MB of language grammar:
- Python: ~2MB
- JavaScript: ~3MB
- Java: ~4MB

### Initialization Time

Language parsers are loaded on first use:
- Cold start: ~50-100ms per language
- Subsequent use: ~1ms

### Recommendations

For production use:
- Only install parsers for languages you actually process
- Use configuration to limit attempted languages
- Consider lazy loading for large applications

## Development

### Adding New Languages

1. **Install the parser:**
   ```bash
   pip install tree-sitter-{language}
   ```

2. **Add to configuration:**
   ```python
   from src.config import SyntaxMaskingConfig

   config = SyntaxMaskingConfig()
   config.add_language_support(
       language="rust",
       semantic_units=["function_item", "impl_item", "struct_item"],
       atomic_units=["identifier", "string_literal", "integer_literal"]
   )
   ```

3. **Test the integration:**
   ```python
   masker = CodeAwareMasking(tokenizer, config=config, languages=["rust"])
   ```

### Language Configuration Reference

Each language needs:
- **semantic_units**: Nodes to mask as complete units (functions, classes, etc.)
- **atomic_units**: Nodes that shouldn't be split (identifiers, literals, etc.)

Refer to the [tree-sitter documentation](https://tree-sitter.github.io/tree-sitter/) for language-specific node types.

## API Reference

### SyntaxMaskingConfig

```python
@dataclass
class SyntaxMaskingConfig:
    supported_languages: Dict[str, Dict[str, List[str]]]  # Language definitions
    default_languages: List[str]                          # Languages to try
    default_mask_ratio: float = 0.15                      # Masking percentage
    log_language_availability: bool = True                # Log parser status
    log_level: str = "INFO"                              # Logging verbosity
```

### CodeAwareMasking

```python
class CodeAwareMasking:
    def __init__(
        self,
        tokenizer,
        config: Optional[SyntaxMaskingConfig] = None,
        languages: Optional[List[str]] = None
    )

    def mask_batch(
        self,
        tokens: torch.Tensor,
        strategy: str = "syntax_aware",
        language: str = "python",
        mask_ratio: float = 0.15
    ) -> Tuple[torch.Tensor, Dict]
```

## Examples

### Basic Usage

```python
from transformers import GPT2Tokenizer
from src.models.syntax_aware_masking import CodeAwareMasking

# Initialize
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
masker = CodeAwareMasking(tokenizer)

# Mask some Python code
code = "def hello():\n    print('world')"
tokens = tokenizer.encode(code, return_tensors='pt')
masked, info = masker.mask_batch(tokens, language="python")

print(f"Original: {tokenizer.decode(tokens[0])}")
print(f"Masked: {tokenizer.decode(masked[0])}")
print(f"Stats: {info}")
```

### Multi-Language Support

```python
# Configure for multiple languages
config = SyntaxMaskingConfig(
    default_languages=["python", "javascript"],
    log_level="INFO"
)
masker = CodeAwareMasking(tokenizer, config=config)

# Use different languages
py_masked, _ = masker.mask_batch(py_tokens, language="python")
js_masked, _ = masker.mask_batch(js_tokens, language="javascript")
```

### Custom Masking Strategy

```python
# Different masking strategies
masked_syntax, _ = masker.mask_batch(tokens, strategy="syntax_aware")
masked_mixed, _ = masker.mask_batch(tokens, strategy="mixed")
masked_functions, _ = masker.mask_batch(tokens, strategy="function_body")
```
