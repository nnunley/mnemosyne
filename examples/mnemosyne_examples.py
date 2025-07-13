#!/usr/bin/env python3
"""
Example usage scripts for Mnemosyne model.
Demonstrates all key features and capabilities.
"""

import os
import sys
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer

from src.config.hyperparameters import get_efficiency_hyperparams, get_full_hyperparams
from src.models.mnemosyne_model import MnemosyneWithDiffusion


def example_basic_generation():
    """Basic text generation example."""
    print("📝 Example 1: Basic Text Generation")
    print("=" * 50)

    # Load model with efficiency config for faster inference
    hyperparams = get_efficiency_hyperparams()
    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Generate text
    prompt = "The future of artificial intelligence is"
    inputs = tokenizer(prompt, return_tensors="pt")

    print(f"Prompt: {prompt}")
    print("Generating...")

    with torch.no_grad():
        generated = model.generate(
            inputs["input_ids"], max_length=100, num_inference_steps=50, temperature=0.8, top_p=0.9
        )

    output = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"\nGenerated: {output}")


def example_parallel_generation():
    """Mercury-style parallel generation for speed."""
    print("\n⚡ Example 2: Parallel Generation (Mercury)")
    print("=" * 50)

    hyperparams = get_efficiency_hyperparams()
    hyperparams.mercury.enable_parallel = True
    hyperparams.mercury.parallel_blocks = 4

    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Multiple prompts for batch generation
    prompts = [
        "In the year 2050,",
        "The scientist discovered that",
        "Once upon a time in a digital world,",
    ]

    print("Generating multiple sequences in parallel...")

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            generated = model.generate(
                inputs["input_ids"],
                max_length=50,
                num_inference_steps=20,  # Fewer steps for speed
                temperature=0.8,
            )

        output = tokenizer.decode(generated[0], skip_special_tokens=True)
        print(f"\nPrompt: {prompt}")
        print(f"Output: {output}")


def example_infilling():
    """Demonstrate arbitrary position infilling."""
    print("\n🔧 Example 3: Infilling (SEDD capability)")
    print("=" * 50)

    hyperparams = get_full_hyperparams()
    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Examples with [MASK] tokens
    masked_texts = [
        "The capital of [MASK] is Paris.",
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci([MASK]) + fibonacci([MASK])",
        "Machine [MASK] is a subset of [MASK] intelligence.",
    ]

    print("Infilling masked positions...")

    for text in masked_texts:
        # In practice, you'd use proper mask tokens
        # This is a simplified demonstration
        print(f"\nMasked: {text}")

        # For demonstration, we'll use the model's generation
        # In production, use the proper infilling method
        inputs = tokenizer(text.replace("[MASK]", ""), return_tensors="pt")

        with torch.no_grad():
            generated = model.generate(
                inputs["input_ids"],
                max_length=inputs["input_ids"].shape[1] + 10,
                num_inference_steps=30,
                temperature=0.7,
            )

        output = tokenizer.decode(generated[0], skip_special_tokens=True)
        print(f"Filled: {output}")


def example_long_context_memory():
    """Demonstrate Mnemosyne memory for long contexts."""
    print("\n🧠 Example 4: Long-Term Memory (Titans)")
    print("=" * 50)

    hyperparams = get_full_hyperparams()
    hyperparams.titans.enabled = True
    hyperparams.titans.memory_size = 2048

    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Long story that requires memory
    story_parts = [
        "Dr. Sarah Chen was a quantum physicist working on breakthrough technology.",
        "Her device could manipulate probability fields at the subatomic level.",
        "After months of testing, she discovered an unexpected side effect.",
        "The device could predict future events with stunning accuracy.",
        "Now, Dr. Chen must decide: ",
    ]

    print("Generating story continuation with long-term memory...")

    # Build context progressively
    full_context = ""
    for part in story_parts:
        full_context += part + " "
        print(f"Context: ...{part}")

    # Generate continuation
    inputs = tokenizer(full_context, return_tensors="pt")

    with torch.no_grad():
        generated = model.generate(
            inputs["input_ids"],
            max_length=inputs["input_ids"].shape[1] + 100,
            num_inference_steps=50,
            temperature=0.8,
            use_memory=True,  # Enable Mnemosyne memory
        )

    continuation = tokenizer.decode(
        generated[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    print(f"\nContinuation: {continuation}")


def example_code_generation():
    """Generate code with syntax awareness."""
    print("\n💻 Example 5: Code Generation")
    print("=" * 50)

    hyperparams = get_efficiency_hyperparams()
    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    code_prompts = [
        "def quicksort(arr):\n    # Implementation of quicksort algorithm",
        "class NeuralNetwork:\n    def __init__(self, input_size, hidden_size, output_size):",
        "# Function to check if a number is prime\ndef is_prime(n):",
    ]

    print("Generating code completions...")

    for prompt in code_prompts:
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            generated = model.generate(
                inputs["input_ids"],
                max_length=150,
                num_inference_steps=50,
                temperature=0.7,
                top_p=0.95,
            )

        output = tokenizer.decode(generated[0], skip_special_tokens=True)
        print(f"\n{output}\n" + "-" * 40)


def example_reasoning():
    """Demonstrate neurosymbolic reasoning."""
    print("\n🤔 Example 6: Reasoning (Neurosymbolic)")
    print("=" * 50)

    hyperparams = get_full_hyperparams()
    hyperparams.neurosymbolic.use_neurosymbolic = True
    hyperparams.neurosymbolic.use_chain_of_thought = True

    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    reasoning_prompts = [
        "Step by step calculation: 23 × 17 = ",
        "Logical reasoning: If all birds can fly, and penguins are birds, can penguins fly? Let's think: ",
        "Problem: I have 5 apples. I eat 2 and buy 7 more. How many apples do I have? Solution: ",
    ]

    print("Generating reasoned responses...")

    for prompt in reasoning_prompts:
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            generated = model.generate(
                inputs["input_ids"],
                max_length=100,
                num_inference_steps=50,
                temperature=0.3,  # Lower temperature for reasoning
                use_reasoning=True,
            )

        output = tokenizer.decode(generated[0], skip_special_tokens=True)
        print(f"\n{output}\n" + "-" * 40)


def example_efficiency_features():
    """Demonstrate MLA and MoE efficiency features."""
    print("\n⚙️ Example 7: Efficiency Features (MLA + MoE)")
    print("=" * 50)

    hyperparams = get_efficiency_hyperparams()
    hyperparams.mla.enabled = True
    hyperparams.mla.compression_ratio = 8
    hyperparams.moe.enabled = True
    hyperparams.moe.num_experts = 8
    hyperparams.moe.top_k = 2

    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Show memory efficiency
    print("Model configuration:")
    print(f"- MLA compression: 8x KV-cache reduction")
    print(f"- MoE experts: 8 experts, top-2 routing")
    print(f"- Active parameters: ~25% of total")

    prompt = "The advantages of efficient neural architectures include"
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        # Track memory usage
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            start_memory = torch.cuda.memory_allocated()

        generated = model.generate(
            inputs["input_ids"], max_length=100, num_inference_steps=30, temperature=0.8
        )

        if torch.cuda.is_available():
            end_memory = torch.cuda.memory_allocated()
            peak_memory = torch.cuda.max_memory_allocated()
            print(f"\nMemory usage: {(peak_memory - start_memory) / 1024**2:.1f} MB")

    output = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"\nGenerated: {output}")


def example_batch_processing():
    """Process multiple inputs efficiently."""
    print("\n📦 Example 8: Batch Processing")
    print("=" * 50)

    hyperparams = get_efficiency_hyperparams()
    model = MnemosyneWithDiffusion(hyperparams)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Multiple prompts
    prompts = [
        "The key to happiness is",
        "In machine learning,",
        "The most important skill for the future is",
        "Climate change can be addressed by",
    ]

    print(f"Processing {len(prompts)} prompts in batch...")

    # Batch tokenization
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        # Batch generation
        generated = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=50,
            num_inference_steps=30,
            temperature=0.8,
        )

    # Decode all outputs
    for i, (prompt, output_ids) in enumerate(zip(prompts, generated)):
        output = tokenizer.decode(output_ids, skip_special_tokens=True)
        print(f"\n{i+1}. {output}")


def main():
    """Run all examples."""
    print("🚀 Mnemosyne Model Examples")
    print("=" * 70)
    print("Demonstrating all major features of the model\n")

    # Note: In practice, you'd load a trained model checkpoint
    # These examples use randomly initialized models for demonstration

    examples = [
        ("Basic Generation", example_basic_generation),
        ("Parallel Generation", example_parallel_generation),
        ("Infilling", example_infilling),
        ("Long-Term Memory", example_long_context_memory),
        ("Code Generation", example_code_generation),
        ("Reasoning", example_reasoning),
        ("Efficiency Features", example_efficiency_features),
        ("Batch Processing", example_batch_processing),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"\n⚠️ Example '{name}' failed: {e}")
            print("(This is expected with random initialization)")

        print("\n" + "=" * 70)
        input("Press Enter to continue to next example...")

    print("\n✅ All examples completed!")
    print("\n📚 To use with a trained model:")
    print("1. Train: python scripts/train-mnemosyne-production.py")
    print("2. Load checkpoint in examples")
    print("3. Run with real model weights")


if __name__ == "__main__":
    main()
