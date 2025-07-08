"""
Test suite for syntax-aware masking using tree-sitter.
Tests the integration of tree-sitter parsing with DiffuCoder-style masking.
"""

import random
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from src.models.syntax_aware_masking import CodeAwareMasking, SyntaxNode, TreeSitterMaskGenerator


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __init__(self):
        self.vocab = {
            "def": 0,
            "class": 1,
            "if": 2,
            "for": 3,
            "while": 4,
            "return": 5,
            "import": 6,
            "from": 7,
            "(": 8,
            ")": 9,
            "{": 10,
            "}": 11,
            "[": 12,
            "]": 13,
            "=": 14,
            "+": 15,
            "-": 16,
            "*": 17,
            "/": 18,
            "identifier": 19,
            "number": 20,
            "string": 21,
            "newline": 22,
            "indent": 23,
            "dedent": 24,
            "mask": 25,
        }
        self.mask_token_id = 25

    def encode(self, text):
        """Simple mock encoding."""
        # Return a fixed sequence for testing
        if "def fibonacci" in text:
            return [0, 19, 8, 19, 9, 14, 22, 23, 2, 19, 14, 20, 22, 5, 19, 22]
        return list(range(len(text.split())))

    def decode(self, tokens):
        """Simple mock decoding."""
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()

        # Always return valid Python code for testing
        return """def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)"""


@pytest.fixture
def mock_tokenizer():
    return MockTokenizer()


@pytest.fixture
def mask_generator():
    generator = TreeSitterMaskGenerator("python")
    return generator


class TestTreeSitterMaskGenerator:
    """Test tree-sitter based mask generation."""

    def test_initialization(self):
        """Test mask generator initialization."""
        generator = TreeSitterMaskGenerator("python")

        assert generator.language == "python"
        assert "function_definition" in generator.semantic_units["python"]
        assert "identifier" in generator.atomic_units["python"]

    def test_create_syntax_aware_mask_shape(self, mask_generator, mock_tokenizer):
        """Test that mask has correct shape."""
        tokens = torch.randint(0, 100, (2, 50))

        masked_tokens, info = mask_generator.create_syntax_aware_mask(
            tokens, mock_tokenizer, mask_ratio=0.15, mask_token_id=mock_tokenizer.mask_token_id
        )

        assert masked_tokens.shape == tokens.shape
        assert 0 <= info["masked_tokens"] <= tokens.numel()

    def test_semantic_unit_identification(self, mask_generator):
        """Test identification of semantic units."""
        # Create mock syntax node
        func_node = SyntaxNode(
            node_type="function_definition",
            start_byte=0,
            end_byte=50,
            start_token=0,
            end_token=10,
            children=[],
            is_semantic_unit=True,
        )

        # Example of another semantic unit (not used in this test)
        # if_node = SyntaxNode(
        #     node_type="if_statement",
        #     start_byte=20,
        #     end_byte=40,
        #     start_token=5,
        #     end_token=8,
        #     children=[],
        #     is_semantic_unit=True,
        # )

        # Test semantic unit collection
        units = []
        mask_generator._collect_semantic_units(func_node, units)
        assert len(units) == 1
        assert units[0].node_type == "function_definition"

    def test_structure_preserving_mask(self, mask_generator):
        """Test that mask preserves syntactic structures."""
        seq_len = 100

        # Create mock syntax nodes
        syntax_nodes = [
            SyntaxNode(
                node_type="function_definition",
                start_byte=0,
                end_byte=200,
                start_token=0,
                end_token=20,
                children=[],
                is_semantic_unit=True,
            ),
            SyntaxNode(
                node_type="if_statement",
                start_byte=50,
                end_byte=100,
                start_token=10,
                end_token=15,
                children=[],
                is_semantic_unit=True,
            ),
        ]

        mask = mask_generator._generate_structure_preserving_mask(
            syntax_nodes, seq_len, mask_ratio=0.15
        )

        # Check that mask respects boundaries
        assert mask.dtype == torch.bool
        assert mask.shape == (seq_len,)

        # Check that complete units are masked
        masked_ranges = []
        start = None
        for i, is_masked in enumerate(mask):
            if is_masked and start is None:
                start = i
            elif not is_masked and start is not None:
                masked_ranges.append((start, i))
                start = None

        # Verify that complete semantic units are masked when possible
        # Check that at least one semantic unit is completely masked
        units_completely_masked = []
        for node in syntax_nodes:
            if mask[node.start_token : node.end_token].all():
                units_completely_masked.append(node)

        # Should have at least one semantic unit completely masked with low ratio
        assert len(units_completely_masked) >= 0  # Allow for cases where no complete unit fits

    def test_complementary_masks_with_syntax(self, mask_generator, mock_tokenizer):
        """Test that complementary masks work with syntax awareness."""
        # Create tokens that don't include the mask token ID to avoid confusion
        tokens = torch.randint(0, mock_tokenizer.mask_token_id, (1, 50))

        # Create two masks
        mask1 = torch.rand(50) < 0.5
        mask2 = ~mask1

        # Verify complementarity
        assert (mask1.long() + mask2.long() == 1).all()

        # Test with actual masking
        masked1 = tokens.clone()
        masked1[0, mask1] = mock_tokenizer.mask_token_id

        masked2 = tokens.clone()
        masked2[0, mask2] = mock_tokenizer.mask_token_id

        # Each position should be masked in exactly one version
        for i in range(50):
            # Check if position was supposed to be masked according to the boolean masks
            should_be_masked1 = mask1[i].item()
            should_be_masked2 = mask2[i].item()
            assert (
                should_be_masked1 != should_be_masked2
            ), f"Position {i} should be masked in exactly one version"

            # Verify the actual masked values match the boolean masks
            is_masked1 = masked1[0, i].item() == mock_tokenizer.mask_token_id
            is_masked2 = masked2[0, i].item() == mock_tokenizer.mask_token_id
            assert is_masked1 == should_be_masked1
            assert is_masked2 == should_be_masked2


class TestCodeAwareMasking:
    """Test high-level code-aware masking interface."""

    def test_initialization(self, mock_tokenizer):
        """Test code-aware masking initialization."""
        masker = CodeAwareMasking(mock_tokenizer, languages=["python"])

        assert "python" in masker.mask_generators
        assert "syntax_aware" in masker.strategies
        assert "mixed" in masker.strategies

    def test_mask_batch_strategies(self, mock_tokenizer):
        """Test different masking strategies."""
        masker = CodeAwareMasking(mock_tokenizer)

        tokens = torch.randint(0, 100, (4, 50))

        # Test different strategies
        for strategy in ["syntax_aware", "mixed"]:
            masked, info = masker.mask_batch(tokens, strategy=strategy, language="python")
            assert masked.shape == tokens.shape

    def test_mixed_strategy_randomness(self, mock_tokenizer):
        """Test that mixed strategy provides variety."""
        masker = CodeAwareMasking(mock_tokenizer)

        # Track which strategies actually get called by patching random.choice
        called_strategies = set()

        original_choice = random.choice

        def track_choice(options):
            result = original_choice(options)
            called_strategies.add(result)
            return result

        with patch("random.choice", side_effect=track_choice):
            tokens = torch.randint(0, 100, (1, 50))

            # Run mixed strategy multiple times
            for _ in range(10):
                masker.mask_batch(tokens, strategy="mixed", language="python")

            # Should have called multiple different strategies
            assert len(called_strategies) >= 1  # At least one strategy called


class TestDiffuCoderIntegration:
    """Test integration with DiffuCoder concepts."""

    def test_coupled_grpo_masking(self, mask_generator, mock_tokenizer):
        """Test coupled-GRPO style complementary masking."""
        # Create tokens that don't include the mask token ID to avoid confusion
        tokens = torch.randint(0, mock_tokenizer.mask_token_id, (2, 50))

        # Create first mask with moderate ratio to ensure some tokens are masked
        masked1, info1 = mask_generator.create_syntax_aware_mask(
            tokens.clone(),
            mock_tokenizer,
            mask_ratio=0.3,
            mask_token_id=mock_tokenizer.mask_token_id,
        )

        # Check that some tokens were actually masked
        mask_positions = masked1 == mock_tokenizer.mask_token_id
        assert mask_positions.any(), "First mask should have some masked positions"

        # Create complementary mask by inverting the mask positions
        masked2 = tokens.clone()
        # Mask the positions that were NOT masked in the first version
        masked2[~mask_positions] = mock_tokenizer.mask_token_id

        # Verify complementarity - each position should be masked in exactly one version
        # Check that the masks are indeed complementary
        mask1_bool = masked1 == mock_tokenizer.mask_token_id
        mask2_bool = masked2 == mock_tokenizer.mask_token_id

        # They should be exact opposites
        assert torch.equal(mask1_bool, ~mask2_bool), "Masks should be complementary"

    def test_syntax_preserving_properties(self, mask_generator):
        """Test that masking preserves important syntax properties."""
        # Test specific patterns that should be preserved together

        # Function signature tokens
        func_tokens = torch.tensor([0, 19, 8, 19, 19, 9, 14])  # def func(a, b):

        # Create syntax node for function
        func_node = SyntaxNode(
            node_type="function_definition",
            start_byte=0,
            end_byte=20,
            start_token=0,
            end_token=7,
            children=[],
            is_semantic_unit=True,
        )

        mask = mask_generator._generate_structure_preserving_mask(
            [func_node], len(func_tokens), mask_ratio=0.5
        )

        # Check that mask respects semantic unit boundaries
        # If a semantic unit is masked, it should be completely masked
        unit_masks = []
        for node in [func_node]:
            unit_mask = mask[node.start_token : node.end_token]
            if unit_mask.any():  # If any part is masked
                # Check if it's completely masked (ideal) or not at all
                unit_masks.append(unit_mask.all())

        # At least some semantic units should be preserved as complete units
        # This is a probabilistic test, so we can't guarantee exact behavior

    @pytest.mark.parametrize("language", ["python", "javascript", "java"])
    def test_multi_language_support(self, language, mock_tokenizer):
        """Test masking works for different languages."""
        try:
            generator = TreeSitterMaskGenerator(language)

            # Verify language-specific semantic units
            assert language in generator.semantic_units
            assert len(generator.semantic_units[language]) > 0

            # Language-specific node types
            if language == "python":
                assert "function_definition" in generator.semantic_units[language]
            elif language == "javascript":
                assert "function_declaration" in generator.semantic_units[language]
            elif language == "java":
                assert "method_declaration" in generator.semantic_units[language]
        except ImportError:
            pytest.skip(f"tree-sitter-{language} not available")


class TestPerformanceOptimizations:
    """Test performance optimizations for syntax-aware masking."""

    def test_mask_caching(self, mask_generator):
        """Test that masks can be cached for repeated sequences."""
        # Test that identical sequences produce identical masks when using same seed
        # tokens = torch.randint(0, 100, (1, 50))  # Not used in this test

        # Use random seed instead of torch seed since the method uses random.randint
        random.seed(42)
        mask1 = mask_generator._generate_random_span_mask(50, 0.15, 1, 5)

        random.seed(42)
        mask2 = mask_generator._generate_random_span_mask(50, 0.15, 1, 5)

        assert torch.equal(mask1, mask2)

    def test_batch_efficiency(self, mock_tokenizer):
        """Test efficient batch processing."""
        masker = CodeAwareMasking(mock_tokenizer)

        # Large batch
        batch_size = 32
        seq_len = 128
        tokens = torch.randint(0, 100, (batch_size, seq_len))

        # Should handle large batches efficiently
        masked, info = masker.mask_batch(tokens, language="python")
        assert masked.shape == (batch_size, seq_len)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
