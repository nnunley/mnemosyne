#!/usr/bin/env python3
"""
Test different tokenizers to compare their multilingual capabilities.

This script helps visualize how different tokenizers handle various languages
and can inform the choice for Stage 2 training.
"""

import os
import sys
from typing import Dict, List

# Suppress transformers warnings
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "true"


def test_tokenizers():
    """Compare different tokenizers on multilingual text."""

    # Test sentences in different languages
    test_texts = {
        "English": "The quick brown fox jumps over the lazy dog.",
        "Chinese": "人工智能正在改变我们的生活方式。",
        "Japanese": "桜の花が美しく咲いています。",
        "Korean": "안녕하세요, 오늘 날씨가 좋네요.",
        "Arabic": "مرحبا بك في عالم الذكاء الاصطناعي.",
        "Hindi": "कृत्रिम बुद्धिमत्ता हमारे जीवन को बदल रही है।",
        "Russian": "Искусственный интеллект меняет нашу жизнь.",
        "Spanish": "La inteligencia artificial está cambiando nuestras vidas.",
        "Code": "def fibonacci(n): return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
        "Mixed": "Hello 世界! AI is 素晴らしい, não é? Да, c'est vrai! 🌍",
    }

    print("Installing required packages...")
    import subprocess

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "transformers", "sentencepiece", "protobuf"]
    )

    from transformers import AutoTokenizer, GPT2Tokenizer, T5Tokenizer, XLMRobertaTokenizer

    # Initialize tokenizers
    print("\nLoading tokenizers...")
    tokenizers = {}

    try:
        tokenizers["GPT-2"] = GPT2Tokenizer.from_pretrained("gpt2")
        print("✓ GPT-2 tokenizer loaded")
    except Exception as e:
        print(f"✗ GPT-2 failed: {e}")

    try:
        tokenizers["XLM-RoBERTa"] = XLMRobertaTokenizer.from_pretrained("xlm-roberta-base")
        print("✓ XLM-RoBERTa tokenizer loaded")
    except Exception as e:
        print(f"✗ XLM-RoBERTa failed: {e}")

    try:
        tokenizers["mT5"] = T5Tokenizer.from_pretrained("google/mt5-small")
        print("✓ mT5 tokenizer loaded")
    except Exception as e:
        print(f"✗ mT5 failed: {e}")

    # Compare tokenization
    print("\n" + "=" * 80)
    print("TOKENIZATION COMPARISON")
    print("=" * 80)

    for text_name, text in test_texts.items():
        print(f"\n📝 {text_name}: {text}")
        print("-" * 60)

        for tokenizer_name, tokenizer in tokenizers.items():
            try:
                # Tokenize
                tokens = tokenizer.tokenize(text)
                token_ids = tokenizer.encode(text)

                # Calculate efficiency (characters per token)
                efficiency = len(text) / len(tokens) if tokens else 0

                print(f"\n{tokenizer_name}:")
                print(f"  Tokens: {len(tokens)}")
                print(f"  Efficiency: {efficiency:.2f} chars/token")
                print(f"  First 10 tokens: {tokens[:10]}")

                # Check if it preserves the text
                decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
                preserves = decoded.strip() == text.strip()
                print(f"  Preserves text: {'✓' if preserves else '✗'}")

                # Special check for unknown tokens
                unk_tokens = [t for t in tokens if "unk" in t.lower() or "�" in t]
                if unk_tokens:
                    print(f"  ⚠️  Unknown tokens: {len(unk_tokens)}")

            except Exception as e:
                print(f"\n{tokenizer_name}: ❌ Error - {e}")

    # Vocabulary comparison
    print("\n" + "=" * 80)
    print("VOCABULARY COMPARISON")
    print("=" * 80)

    for tokenizer_name, tokenizer in tokenizers.items():
        print(f"\n{tokenizer_name}:")
        print(f"  Vocabulary size: {tokenizer.vocab_size:,}")

        # Check for special tokens
        special_tokens = []
        for attr in ["pad_token", "unk_token", "bos_token", "eos_token", "sep_token"]:
            token = getattr(tokenizer, attr, None)
            if token:
                special_tokens.append(f"{attr}='{token}'")
        print(f"  Special tokens: {', '.join(special_tokens)}")

    # Performance estimation
    print("\n" + "=" * 80)
    print("PERFORMANCE ESTIMATION")
    print("=" * 80)

    base_params = 100_000_000  # 100M base parameters

    for tokenizer_name, tokenizer in tokenizers.items():
        vocab_size = tokenizer.vocab_size
        hidden_size = 768  # Standard size

        # Embedding parameters
        embedding_params = vocab_size * hidden_size * 2  # Input + output embeddings
        total_params = base_params + embedding_params

        # Memory estimation (4 bytes per parameter)
        memory_gb = (total_params * 4) / (1024**3)

        print(f"\n{tokenizer_name}:")
        print(f"  Embedding parameters: {embedding_params:,}")
        print(f"  Total model parameters: {total_params:,}")
        print(f"  Estimated GPU memory: {memory_gb:.1f} GB")
        print(f"  Training speed factor: {50257/vocab_size:.2f}x")

    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)

    print("\n1. For English-only models:")
    print("   → Use GPT-2 tokenizer (fastest, most efficient)")

    print("\n2. For multilingual models:")
    print("   → Use XLM-RoBERTa tokenizer (best coverage)")

    print("\n3. For code + multilingual:")
    print("   → Use XLM-RoBERTa or custom tokenizer")

    print("\n4. For research/experimentation:")
    print("   → Start with GPT-2, expand to XLM-RoBERTa later")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    test_tokenizers()
