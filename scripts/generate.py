#!/usr/bin/env python3
"""
Generation script for Mnemosyne model.

Supports both autoregressive and diffusion-based generation.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer

from src.models.mnemosyne_model import MnemosyneWithDiffusion


def load_model(checkpoint_path: str, device: torch.device) -> MnemosyneWithDiffusion:
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model config
    config = checkpoint["config"]

    # Create model
    model = MnemosyneWithDiffusion(config)

    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def generate_autoregressive(
    model: MnemosyneWithDiffusion,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_length: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Generate text using autoregressive decoding."""
    # Encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # Generate
    start_time = time.time()
    with torch.no_grad():
        output_ids = model.model.generate(
            input_ids=input_ids,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=True,
        )

    generation_time = time.time() - start_time

    # Decode
    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Calculate tokens per second
    num_generated = output_ids.shape[1] - input_ids.shape[1]
    tokens_per_sec = num_generated / generation_time

    return generated_text, tokens_per_sec


def generate_diffusion(
    model: MnemosyneWithDiffusion,
    tokenizer: AutoTokenizer,
    seq_length: int = 128,
    num_samples: int = 1,
    temperature: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> List[str]:
    """Generate text using diffusion sampling."""
    # Sample from diffusion
    start_time = time.time()
    with torch.no_grad():
        output_ids = model.sample(
            num_samples=num_samples, seq_length=seq_length, temperature=temperature, device=device
        )

    generation_time = time.time() - start_time

    # Decode all samples
    generated_texts = []
    for i in range(num_samples):
        text = tokenizer.decode(output_ids[i], skip_special_tokens=True)
        generated_texts.append(text)

    # Calculate tokens per second
    total_tokens = num_samples * seq_length
    tokens_per_sec = total_tokens / generation_time

    return generated_texts, tokens_per_sec


def main():
    parser = argparse.ArgumentParser(description="Generate text with Mnemosyne")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--prompt", type=str, default="", help="Prompt for generation")
    parser.add_argument(
        "--mode",
        type=str,
        default="autoregressive",
        choices=["autoregressive", "diffusion"],
        help="Generation mode",
    )
    parser.add_argument("--max-length", type=int, default=100, help="Maximum generation length")
    parser.add_argument("--seq-length", type=int, default=128, help="Sequence length for diffusion")
    parser.add_argument(
        "--num-samples", type=int, default=1, help="Number of samples for diffusion"
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p (nucleus) sampling")
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = parser.parse_args()

    print("🌊 Mnemosyne Text Generation")
    print("=" * 50)

    # Load model
    device = torch.device(args.device)
    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    print(f"Model loaded on {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Generate based on mode
    if args.mode == "autoregressive":
        if not args.prompt:
            args.prompt = "Once upon a time"

        print(f"\nPrompt: {args.prompt}")
        print(f"Generating up to {args.max_length} tokens...")

        generated_text, tokens_per_sec = generate_autoregressive(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device,
        )

        print(f"\nGenerated text:\n{generated_text}")
        print(f"\nGeneration speed: {tokens_per_sec:.1f} tokens/sec")

    else:  # diffusion mode
        print(f"\nGenerating {args.num_samples} sample(s) of length {args.seq_length}...")

        generated_texts, tokens_per_sec = generate_diffusion(
            model=model,
            tokenizer=tokenizer,
            seq_length=args.seq_length,
            num_samples=args.num_samples,
            temperature=args.temperature,
            device=device,
        )

        for i, text in enumerate(generated_texts):
            print(f"\nSample {i+1}:\n{text}")

        print(f"\nGeneration speed: {tokens_per_sec:.1f} tokens/sec")

    print("\n✅ Generation complete!")


if __name__ == "__main__":
    main()
