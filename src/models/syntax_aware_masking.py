"""
Syntax-aware masking using tree-sitter for code generation.
Based on DiffuCoder's approach to preserving code structure during diffusion.
"""

import logging
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import tree_sitter
from tree_sitter import Language, Parser

from src.config import SyntaxMaskingConfig

logger = logging.getLogger(__name__)

# Optional plugin architecture support
try:
    from src.models.language_plugins import LanguageParserRegistry, get_registry

    PLUGIN_SUPPORT = True
except ImportError:
    PLUGIN_SUPPORT = False


@dataclass
class SyntaxNode:
    """Represents a syntax node with token boundaries."""

    node_type: str
    start_byte: int
    end_byte: int
    start_token: int
    end_token: int
    children: List["SyntaxNode"]
    is_semantic_unit: bool


class TreeSitterMaskGenerator:
    """Generate syntax-aware masks using tree-sitter parsing."""

    def __init__(self, language: str = "python", config: Optional[SyntaxMaskingConfig] = None):
        self.language = language
        self.config = config or SyntaxMaskingConfig()

        # Validate that the language is supported in configuration
        if not self.config.is_language_supported(language):
            raise ValueError(
                f"Language '{language}' not supported in configuration. "
                f"Supported languages: {list(self.config.supported_languages.keys())}"
            )

        self.parser = self._init_parser(language)

        # Get language-specific configuration
        lang_config = self.config.get_language_config(language)
        self.semantic_units = {language: set(lang_config["semantic_units"])}
        self.atomic_units = {language: set(lang_config["atomic_units"])}

    def _init_parser(self, language: str) -> Parser:
        """Initialize tree-sitter parser for the specified language."""
        # Try plugin architecture first if available
        if PLUGIN_SUPPORT:
            registry = get_registry()
            parser = registry.get_parser(language)
            if parser is not None:
                logger.debug(
                    f"Successfully initialized tree-sitter parser for {language} via plugin"
                )
                return parser
            logger.debug(
                f"Plugin architecture available but no parser for {language}, falling back to direct loading"
            )

        # Fallback to direct loading
        try:
            if language == "python":
                from tree_sitter_python import language

                lang = tree_sitter.Language(language())
            elif language == "javascript":
                from tree_sitter_javascript import language

                lang = tree_sitter.Language(language())
            elif language == "java":
                from tree_sitter_java import language

                lang = tree_sitter.Language(language())
            else:
                raise ValueError(f"Unsupported language: {language}")
        except ImportError as e:
            # If tree-sitter language library is not available, raise error
            logger.warning(f"tree-sitter-{language} not available: {e}")
            raise ImportError(
                f"tree-sitter-{language} not installed. Run: pip install tree-sitter-{language}"
            ) from e

        # Create parser with the language
        logger.debug(f"Successfully initialized tree-sitter parser for {language}")
        parser = Parser(lang)
        return parser

    def create_syntax_aware_mask(
        self,
        tokens: torch.Tensor,
        tokenizer,
        mask_ratio: float = 0.15,
        min_span_size: int = 1,
        max_span_size: int = 10,
        preserve_structure: bool = True,
        mask_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, any]]:
        """
        Create a syntax-aware mask for code tokens.

        Args:
            tokens: Token tensor [batch_size, seq_len]
            tokenizer: Tokenizer to decode tokens to text
            mask_ratio: Proportion of tokens to mask
            min_span_size: Minimum size of masked spans
            max_span_size: Maximum size of masked spans
            preserve_structure: Whether to preserve syntactic boundaries
            mask_token_id: Token ID to use for masking

        Returns:
            masked_tokens: Tensor with masked tokens
            mask_info: Dictionary with masking statistics
        """
        batch_size, seq_len = tokens.shape
        masked_tokens = tokens.clone()

        total_masked = 0
        mask_info = {
            "total_tokens": batch_size * seq_len,
            "masked_tokens": 0,
            "masked_spans": [],
            "preserved_structures": [],
        }

        for batch_idx in range(batch_size):
            # Decode tokens to text
            text = tokenizer.decode(tokens[batch_idx])

            # Parse with tree-sitter
            tree = self.parser.parse(bytes(text, "utf8"))

            # Build token-to-byte mapping
            token_to_byte = self._build_token_byte_mapping(tokens[batch_idx], tokenizer)

            # Extract syntax nodes
            syntax_nodes = self._extract_syntax_nodes(tree.root_node, token_to_byte)

            # Generate mask based on syntax
            if preserve_structure:
                mask = self._generate_structure_preserving_mask(syntax_nodes, seq_len, mask_ratio)
            else:
                mask = self._generate_random_span_mask(
                    seq_len, mask_ratio, min_span_size, max_span_size
                )

            # Apply mask
            if mask_token_id is not None:
                masked_tokens[batch_idx][mask] = mask_token_id

            # Update statistics
            total_masked += mask.sum().item()
            mask_info["masked_spans"].append(self._get_masked_spans(mask))

        mask_info["masked_tokens"] = total_masked
        mask_info["mask_ratio_actual"] = total_masked / (batch_size * seq_len)

        return masked_tokens, mask_info

    def _build_token_byte_mapping(self, tokens, tokenizer) -> List[Tuple[int, int]]:
        """Build mapping from token indices to byte positions."""
        token_to_byte = []
        current_byte = 0

        for i, token_id in enumerate(tokens):
            token_text = tokenizer.decode([token_id])
            token_bytes = len(token_text.encode("utf-8"))
            token_to_byte.append((current_byte, current_byte + token_bytes))
            current_byte += token_bytes

        return token_to_byte

    def _extract_syntax_nodes(
        self,
        node,
        token_to_byte: List[Tuple[int, int]],
        parent_type: Optional[str] = None,
    ) -> List[SyntaxNode]:
        """Recursively extract syntax nodes with token boundaries."""
        nodes = []

        # Find token indices for this node
        start_token = self._byte_to_token(node.start_byte, token_to_byte)
        end_token = self._byte_to_token(node.end_byte, token_to_byte)

        # Check if this is a semantic unit
        is_semantic = node.type in self.semantic_units.get(
            self.language, set()
        ) or node.type in self.atomic_units.get(self.language, set())

        # Create syntax node
        syntax_node = SyntaxNode(
            node_type=node.type,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            start_token=start_token,
            end_token=end_token,
            children=[],
            is_semantic_unit=is_semantic,
        )

        # Process children
        for child in node.children:
            child_nodes = self._extract_syntax_nodes(child, token_to_byte, node.type)
            syntax_node.children.extend(child_nodes)

        nodes.append(syntax_node)
        return nodes

    def _byte_to_token(self, byte_pos: int, token_to_byte: List[Tuple[int, int]]) -> int:
        """Convert byte position to token index."""
        for i, (start, end) in enumerate(token_to_byte):
            if start <= byte_pos < end:
                return i
        return len(token_to_byte) - 1

    def _generate_structure_preserving_mask(
        self, syntax_nodes: List[SyntaxNode], seq_len: int, mask_ratio: float
    ) -> torch.Tensor:
        """Generate mask that preserves syntactic structures."""
        mask = torch.zeros(seq_len, dtype=torch.bool)
        target_masked = int(seq_len * mask_ratio)

        # Collect all semantic units
        semantic_units = []
        for node in syntax_nodes:
            self._collect_semantic_units(node, semantic_units)

        # Sort by size (prefer masking larger units)
        semantic_units.sort(key=lambda x: x.end_token - x.start_token, reverse=True)

        # Mask complete semantic units
        masked_count = 0
        for unit in semantic_units:
            unit_size = unit.end_token - unit.start_token

            # Skip if it would exceed our target
            if masked_count + unit_size > target_masked * 1.2:  # Allow 20% overage
                continue

            # Skip if already masked
            if mask[unit.start_token : unit.end_token].any():
                continue

            # Apply mask
            mask[unit.start_token : unit.end_token] = True
            masked_count += unit_size

            # Stop if we've reached target
            if masked_count >= target_masked:
                break

        # If we haven't masked enough, add random tokens
        if masked_count < target_masked:
            remaining = target_masked - masked_count
            unmask_indices = torch.where(~mask)[0]
            if len(unmask_indices) > 0:
                random_indices = torch.randperm(len(unmask_indices))[:remaining]
                mask[unmask_indices[random_indices]] = True

        return mask

    def _collect_semantic_units(self, node: SyntaxNode, units: List[SyntaxNode]):
        """Recursively collect semantic units from syntax tree."""
        if node.is_semantic_unit:
            units.append(node)
        else:
            # If not semantic unit, collect from children
            for child in node.children:
                self._collect_semantic_units(child, units)

    def _generate_random_span_mask(
        self, seq_len: int, mask_ratio: float, min_span: int, max_span: int
    ) -> torch.Tensor:
        """Generate random span mask (fallback when not preserving structure)."""
        mask = torch.zeros(seq_len, dtype=torch.bool)
        target_masked = int(seq_len * mask_ratio)
        masked_count = 0

        while masked_count < target_masked:
            # Random span size
            span_size = random.randint(min_span, min(max_span, target_masked - masked_count))

            # Random position
            max_start = seq_len - span_size
            if max_start <= 0:
                break

            start_pos = random.randint(0, max_start)

            # Apply mask
            mask[start_pos : start_pos + span_size] = True
            masked_count += span_size

        return mask

    def _get_masked_spans(self, mask: torch.Tensor) -> List[Tuple[int, int]]:
        """Extract continuous masked spans from mask tensor."""
        spans = []
        in_span = False
        start = 0

        for i, is_masked in enumerate(mask):
            if is_masked and not in_span:
                start = i
                in_span = True
            elif not is_masked and in_span:
                spans.append((start, i))
                in_span = False

        if in_span:
            spans.append((start, len(mask)))

        return spans


class CodeAwareMasking:
    """High-level interface for code-aware masking strategies."""

    def __init__(
        self,
        tokenizer,
        config: Optional[SyntaxMaskingConfig] = None,
        languages: Optional[List[str]] = None,
    ):
        self.tokenizer = tokenizer
        self.config = config or SyntaxMaskingConfig()
        self.mask_generators = {}

        # Use provided languages or default from config
        target_languages = languages or self.config.default_languages

        # Configure logging level
        log_level = getattr(logging, self.config.log_level)
        logger.setLevel(log_level)

        # Only initialize mask generators for available languages
        for lang in target_languages:
            try:
                self.mask_generators[lang] = TreeSitterMaskGenerator(lang, self.config)
                if self.config.log_language_availability:
                    logger.info(f"Enabled syntax-aware masking for {lang}")
            except ImportError:
                # Skip languages without tree-sitter support
                if self.config.log_language_availability:
                    logger.debug(f"Skipping {lang}: tree-sitter-{lang} not available")
                pass
            except ValueError as e:
                # Language not configured
                if self.config.log_language_availability:
                    logger.warning(f"Skipping {lang}: {e}")
                pass

        if not self.mask_generators:
            logger.warning("No tree-sitter parsers available - syntax-aware masking disabled")
        else:
            if self.config.log_language_availability:
                logger.info(
                    f"Initialized syntax-aware masking for languages: {list(self.mask_generators.keys())}"
                )

        # Masking strategies
        self.strategies = {
            "syntax_aware": self._syntax_aware_strategy,
            "docstring": self._docstring_strategy,
            "function_body": self._function_body_strategy,
            "import_aware": self._import_aware_strategy,
            "mixed": self._mixed_strategy,
        }

    def mask_batch(
        self,
        tokens: torch.Tensor,
        strategy: str = "mixed",
        mask_ratio: float = 0.15,
        language: str = "python",
    ) -> Tuple[torch.Tensor, Dict]:
        """Apply masking strategy to a batch of code tokens."""
        if strategy not in self.strategies:
            raise ValueError(f"Unknown strategy: {strategy}")

        if language not in self.mask_generators:
            raise ValueError(f"Unsupported language: {language}")

        return self.strategies[strategy](tokens, mask_ratio, language)

    def _syntax_aware_strategy(self, tokens, mask_ratio, language):
        """Standard syntax-aware masking."""
        generator = self.mask_generators[language]
        return generator.create_syntax_aware_mask(
            tokens, self.tokenizer, mask_ratio, preserve_structure=True
        )

    def _docstring_strategy(self, tokens, mask_ratio, language):
        """Preferentially mask docstrings and comments."""
        # For now, fall back to syntax-aware strategy
        return self._syntax_aware_strategy(tokens, mask_ratio, language)

    def _function_body_strategy(self, tokens, mask_ratio, language):
        """Mask function bodies while preserving signatures."""
        # For now, fall back to syntax-aware strategy
        return self._syntax_aware_strategy(tokens, mask_ratio, language)

    def _import_aware_strategy(self, tokens, mask_ratio, language):
        """Preserve import statements while masking other code."""
        # For now, fall back to syntax-aware strategy
        return self._syntax_aware_strategy(tokens, mask_ratio, language)

    def _mixed_strategy(self, tokens, mask_ratio, language):
        """Mix different strategies for robust training."""
        # Randomly choose a strategy
        strategies = ["syntax_aware", "docstring", "function_body"]
        chosen = random.choice(strategies)
        return self.strategies[chosen](tokens, mask_ratio, language)


# Integration with existing code
def create_diffucoder_mask(tokens, tokenizer, config):
    """Factory function for creating DiffuCoder-style masks."""
    masker = CodeAwareMasking(tokenizer)

    return masker.mask_batch(
        tokens,
        strategy=config.get("mask_strategy", "mixed"),
        mask_ratio=config.get("mask_ratio", 0.15),
        language=config.get("language", "python"),
    )
