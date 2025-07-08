#!/usr/bin/env python3
"""
Test script to verify the language detection and plugin architecture.
"""

import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import SyntaxMaskingConfig  # noqa: E402
from src.models.language_plugins import get_registry  # noqa: E402
from src.models.syntax_aware_masking import CodeAwareMasking  # noqa: E402


def test_configuration():
    """Test the syntax masking configuration."""
    print("=== Testing SyntaxMaskingConfig ===")

    config = SyntaxMaskingConfig()
    print(f"Default languages: {config.default_languages}")
    print(f"Supported languages: {list(config.supported_languages.keys())}")

    # Test adding a new language
    config.add_language_support(
        "rust",
        semantic_units=["function_item", "impl_item", "struct_item"],
        atomic_units=["identifier", "string_literal", "integer_literal"],
    )
    print(f"After adding Rust: {list(config.supported_languages.keys())}")

    # Validate configuration
    try:
        config.validate()
        print("✓ Configuration validation passed")
    except Exception as e:
        print(f"✗ Configuration validation failed: {e}")


def test_plugin_registry():
    """Test the plugin registry."""
    print("\n=== Testing Plugin Registry ===")

    registry = get_registry()

    registered = registry.get_all_registered_languages()
    print(f"Registered languages: {registered}")

    available = registry.get_available_languages()
    print(f"Available languages: {available}")

    for lang in registered:
        is_avail = registry.is_language_available(lang)
        print(f"  {lang}: {'✓' if is_avail else '✗'}")


def test_syntax_masking():
    """Test the syntax masking with configuration."""
    print("\n=== Testing Syntax Masking ===")

    # Mock tokenizer for testing
    class MockTokenizer:
        def __init__(self):
            self.mask_token_id = 50256

        def decode(self, tokens):
            return "def hello():\n    print('world')"

    try:
        config = SyntaxMaskingConfig(
            default_languages=["python"], log_level="DEBUG", log_language_availability=True
        )

        tokenizer = MockTokenizer()
        masker = CodeAwareMasking(tokenizer, config=config)

        print(f"Initialized masker with languages: {list(masker.mask_generators.keys())}")
        print("✓ Syntax masking initialization successful")

    except Exception as e:
        print(f"✗ Syntax masking initialization failed: {e}")


def main():
    """Run all tests."""
    # Set up logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("Testing Language Detection and Plugin Architecture")
    print("=" * 60)

    test_configuration()
    test_plugin_registry()
    test_syntax_masking()

    print("\n" + "=" * 60)
    print("Testing complete!")


if __name__ == "__main__":
    main()
