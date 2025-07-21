# Tree-Sitter Setup for Syntax-Aware Masking

## Overview

Tree-sitter is a parser generator tool and incremental parsing library that builds a concrete syntax tree for source code and efficiently updates it as code is edited. We use it to create syntax-aware masks that preserve code structure during diffusion training.

## Installation

### 1. Core Dependencies

```bash
# Add to requirements.txt
tree-sitter==0.21.3
tree-sitter-python==0.21.0
tree-sitter-javascript==0.21.4
tree-sitter-java==0.21.0
tree-sitter-cpp==0.21.0
tree-sitter-rust==0.21.2
tree-sitter-go==0.21.0
tree-sitter-typescript==0.21.1

# Install all dependencies
pip install -r requirements.txt
```

### 2. Build Language Libraries

```python
# scripts/setup_tree_sitter.py
from tree_sitter import Language
import os

# Build language libraries
Language.build_library(
    # Store the library in the `build` directory
    'build/my-languages.so',
    # Include languages
    [
        'vendor/tree-sitter-python',
        'vendor/tree-sitter-javascript',
        'vendor/tree-sitter-java',
        'vendor/tree-sitter-cpp',
        'vendor/tree-sitter-rust',
        'vendor/tree-sitter-go',
        'vendor/tree-sitter-typescript/typescript',
    ]
)

# Load languages
PY_LANGUAGE = Language('build/my-languages.so', 'python')
JS_LANGUAGE = Language('build/my-languages.so', 'javascript')
JAVA_LANGUAGE = Language('build/my-languages.so', 'java')
```

### 3. Clone Language Repositories

```bash
# Setup script for tree-sitter languages
#!/bin/bash
# scripts/setup_tree_sitter_languages.sh

mkdir -p vendor
cd vendor

# Clone language repositories
git clone https://github.com/tree-sitter/tree-sitter-python.git
git clone https://github.com/tree-sitter/tree-sitter-javascript.git
git clone https://github.com/tree-sitter/tree-sitter-java.git
git clone https://github.com/tree-sitter/tree-sitter-cpp.git
git clone https://github.com/tree-sitter/tree-sitter-rust.git
git clone https://github.com/tree-sitter/tree-sitter-go.git
git clone https://github.com/tree-sitter/tree-sitter-typescript.git

cd ..

# Build the libraries
python scripts/setup_tree_sitter.py
```

## Usage Examples

### Basic Syntax Parsing

```python
from tree_sitter import Parser
from src.models.syntax_aware_masking import TreeSitterMaskGenerator

# Initialize for Python
mask_generator = TreeSitterMaskGenerator(language="python")

# Example code
code = """
def fibonacci(n):
    '''Calculate fibonacci number'''
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)
"""

# Parse and visualize syntax tree
tree = mask_generator.parser.parse(bytes(code, "utf8"))
print(tree.root_node.sexp())
```

### Integration with Training Pipeline

```python
# src/training/data_preprocessing.py
from src.models.syntax_aware_masking import CodeAwareMasking

class CodeDataset(Dataset):
    def __init__(self, data_path, tokenizer, mask_config):
        self.tokenizer = tokenizer
        self.masker = CodeAwareMasking(tokenizer)
        self.mask_config = mask_config
        # Load data...

    def __getitem__(self, idx):
        # Get code sample
        code = self.samples[idx]

        # Tokenize
        tokens = self.tokenizer.encode(code)

        # Apply syntax-aware masking
        masked_tokens, mask_info = self.masker.mask_batch(
            torch.tensor(tokens).unsqueeze(0),
            strategy=self.mask_config["strategy"],
            mask_ratio=self.mask_config["ratio"],
            language=self.detect_language(code)
        )

        return {
            "input_ids": masked_tokens.squeeze(0),
            "labels": tokens,
            "mask_info": mask_info
        }
```

### Custom Masking Strategies

```python
# Example: Mask only function implementations, preserve signatures
class FunctionBodyMasker(TreeSitterMaskGenerator):
    def mask_function_bodies(self, tokens, tokenizer):
        """Mask function bodies while preserving signatures."""
        text = tokenizer.decode(tokens)
        tree = self.parser.parse(bytes(text, "utf8"))

        mask = torch.zeros_like(tokens, dtype=torch.bool)

        # Find all function definitions
        functions = self._find_nodes_by_type(tree.root_node, "function_definition")

        for func_node in functions:
            # Find the body (block) within the function
            body_nodes = self._find_nodes_by_type(func_node, "block")

            for body in body_nodes:
                # Get token range for body
                start_token = self._byte_to_token(body.start_byte)
                end_token = self._byte_to_token(body.end_byte)

                # Mask the body
                mask[start_token:end_token] = True

        return mask
```

## Syntax Node Types Reference

### Python
- `module`: Root node
- `function_definition`: Function declarations
- `class_definition`: Class declarations
- `if_statement`, `for_statement`, `while_statement`: Control flow
- `assignment`: Variable assignments
- `call`: Function calls
- `string`: String literals (including docstrings)
- `comment`: Single-line comments

### JavaScript/TypeScript
- `program`: Root node
- `function_declaration`: Function declarations
- `arrow_function`: Arrow functions
- `class_declaration`: Class declarations
- `variable_declaration`: Variable declarations
- `call_expression`: Function calls
- `template_string`: Template literals

### Java
- `program`: Root node
- `method_declaration`: Method declarations
- `class_declaration`: Class declarations
- `local_variable_declaration`: Variable declarations
- `method_invocation`: Method calls
- `lambda_expression`: Lambda expressions

## Advanced Features

### 1. Hierarchical Masking

```python
def hierarchical_mask(self, tokens, tokenizer, levels=["file", "class", "function", "statement"]):
    """Create masks at different granularity levels."""
    masks = {}

    for level in levels:
        if level == "file":
            # Mask entire file (rare, for special training)
            masks[level] = torch.ones_like(tokens, dtype=torch.bool)
        elif level == "class":
            # Mask entire classes
            masks[level] = self._mask_by_node_type(tokens, "class_definition")
        elif level == "function":
            # Mask entire functions
            masks[level] = self._mask_by_node_type(tokens, "function_definition")
        elif level == "statement":
            # Mask individual statements
            masks[level] = self._mask_statements(tokens)

    return masks
```

### 2. Semantic-Aware Masking

```python
def semantic_aware_mask(self, tokens, tokenizer, preserve_types=["import", "decorator"]):
    """Create masks that preserve semantically important elements."""
    text = tokenizer.decode(tokens)
    tree = self.parser.parse(bytes(text, "utf8"))

    # Start with potential mask for all tokens
    mask = torch.ones_like(tokens, dtype=torch.bool)

    # Preserve specified node types
    for node_type in preserve_types:
        nodes = self._find_nodes_by_type(tree.root_node, node_type)
        for node in nodes:
            start = self._byte_to_token(node.start_byte)
            end = self._byte_to_token(node.end_byte)
            mask[start:end] = False

    # Apply mask ratio constraint
    return self._apply_mask_ratio(mask, target_ratio=0.15)
```

### 3. Error Recovery

```python
def safe_parse(self, code: str, fallback_strategy="random"):
    """Parse with error recovery for malformed code."""
    try:
        tree = self.parser.parse(bytes(code, "utf8"))
        if tree.root_node.has_error:
            # Tree has syntax errors, use fallback
            return self._fallback_parse(code, fallback_strategy)
        return tree
    except Exception as e:
        # Complete parse failure, use fallback
        return self._fallback_parse(code, fallback_strategy)
```

## Performance Optimization

### 1. Caching Parsed Trees

```python
from functools import lru_cache

class CachedTreeSitterMaskGenerator(TreeSitterMaskGenerator):
    @lru_cache(maxsize=1000)
    def _parse_cached(self, code_hash: int):
        """Cache parsed trees for repeated code."""
        # Note: In practice, hash the code content
        return self.parser.parse(bytes(self.code_cache[code_hash], "utf8"))
```

### 2. Batch Processing

```python
def batch_create_masks(self, token_batch, tokenizer, num_workers=4):
    """Process multiple sequences in parallel."""
    from multiprocessing import Pool

    with Pool(num_workers) as pool:
        masks = pool.map(
            lambda tokens: self.create_syntax_aware_mask(tokens, tokenizer),
            token_batch
        )

    return masks
```

## Testing Tree-Sitter Integration

```python
# tests/unit/test_tree_sitter_masking.py
import pytest
from src.models.syntax_aware_masking import TreeSitterMaskGenerator

class TestTreeSitterMasking:
    def test_parse_python_function(self):
        """Test parsing Python function."""
        generator = TreeSitterMaskGenerator("python")
        code = "def hello(name):\n    return f'Hello {name}'"

        tree = generator.parser.parse(bytes(code, "utf8"))
        assert not tree.root_node.has_error

        # Check structure
        functions = generator._find_nodes_by_type(
            tree.root_node, "function_definition"
        )
        assert len(functions) == 1

    def test_syntax_aware_mask_preserves_structure(self):
        """Test that syntax-aware masking preserves code structure."""
        generator = TreeSitterMaskGenerator("python")

        # Create mock tokens
        tokens = torch.arange(50)  # Simplified token sequence

        # Create mask
        mask = generator._generate_structure_preserving_mask(
            syntax_nodes=mock_syntax_nodes,
            seq_len=50,
            mask_ratio=0.15
        )

        # Verify mask properties
        assert mask.sum() / len(mask) <= 0.2  # Within ratio bounds
        # Additional structure preservation tests...
```

## Troubleshooting

### Common Issues

1. **Language library not found**
   ```bash
   # Rebuild language libraries
   python scripts/setup_tree_sitter.py
   ```

2. **Parse errors on valid code**
   ```python
   # Check parser version compatibility
   print(f"Parser version: {tree_sitter.__version__}")
   ```

3. **Memory issues with large files**
   ```python
   # Use streaming parser for large files
   parser.set_timeout_micros(1000000)  # 1 second timeout
   ```

## Integration with DiffuCoder

The tree-sitter based syntax-aware masking directly supports DiffuCoder's approach:

1. **Preserves code structure** during masking
2. **Enables targeted masking** of specific code elements
3. **Supports multiple languages** out of the box
4. **Provides fine-grained control** over what gets masked

This implementation can be directly used in the coupled-GRPO training:

```python
# In training loop
masked_tokens1, info1 = syntax_masker.mask_batch(tokens, strategy="function_body")
masked_tokens2, info2 = syntax_masker.mask_batch(tokens, strategy="docstring")

# Complementary masks ensure complete coverage
loss = coupled_score_entropy_loss(masked_tokens1, masked_tokens2, targets)
```

---

Tree-sitter provides the robust parsing infrastructure needed for DiffuCoder-style syntax-aware masking, enabling better code generation through structure-preserving training.
