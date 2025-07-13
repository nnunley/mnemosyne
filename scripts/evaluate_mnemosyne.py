#!/usr/bin/env python3
"""
Evaluation script for Mnemosyne model.

Computes perplexity and other metrics on validation data.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer

from src.data import create_dataloaders
from src.models.mnemosyne_model import MnemosyneWithDiffusion


def evaluate_perplexity(
    model: MnemosyneWithDiffusion, dataloader, device: torch.device, use_diffusion: bool = False
) -> Dict[str, float]:
    """Evaluate perplexity on a dataset."""
    model.eval()

    total_loss = 0
    total_tokens = 0
    all_losses = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch.get("labels", input_ids).to(device)

            if use_diffusion:
                # Evaluate at multiple timesteps
                batch_size = input_ids.shape[0]
                timestep_losses = []

                for t in [0, 100, 500, 999]:  # Sample timesteps
                    timesteps = torch.full((batch_size,), t, device=device)
                    x_t = model.diffusion.q_sample(input_ids, timesteps)

                    outputs = model(
                        input_ids=x_t,
                        timesteps=timesteps,
                        labels=labels,
                        attention_mask=attention_mask,
                    )
                    timestep_losses.append(outputs["loss"].item())

                # Average loss across timesteps
                loss = np.mean(timestep_losses)
            else:
                # Standard autoregressive evaluation
                outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
                loss = outputs["loss"].item()

            # Count valid tokens
            if attention_mask is not None:
                num_tokens = attention_mask.sum().item()
            else:
                num_tokens = input_ids.numel()

            total_loss += loss * num_tokens
            total_tokens += num_tokens
            all_losses.append(loss)

    # Calculate metrics
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)

    return {
        "loss": avg_loss,
        "perplexity": perplexity,
        "std_loss": np.std(all_losses),
        "num_tokens": total_tokens,
    }


def evaluate_generation_quality(
    model: MnemosyneWithDiffusion,
    tokenizer: AutoTokenizer,
    num_samples: int = 100,
    seq_length: int = 128,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """Evaluate generation quality metrics."""
    model.eval()

    # Generate samples
    with torch.no_grad():
        samples = model.sample(num_samples=num_samples, seq_length=seq_length, device=device)

    # Decode samples
    texts = []
    for i in range(num_samples):
        text = tokenizer.decode(samples[i], skip_special_tokens=True)
        texts.append(text)

    # Calculate diversity metrics
    unique_tokens = set()
    unique_bigrams = set()
    unique_trigrams = set()

    for sample in samples:
        tokens = sample.tolist()
        unique_tokens.update(tokens)

        # Bigrams
        for i in range(len(tokens) - 1):
            unique_bigrams.add((tokens[i], tokens[i + 1]))

        # Trigrams
        for i in range(len(tokens) - 2):
            unique_trigrams.add((tokens[i], tokens[i + 1], tokens[i + 2]))

    # Calculate metrics
    total_tokens = num_samples * seq_length
    total_bigrams = num_samples * (seq_length - 1)
    total_trigrams = num_samples * (seq_length - 2)

    metrics = {
        "unique_token_ratio": len(unique_tokens) / total_tokens,
        "unique_bigram_ratio": len(unique_bigrams) / total_bigrams,
        "unique_trigram_ratio": len(unique_trigrams) / total_trigrams,
        "num_samples": num_samples,
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate Mnemosyne model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data", type=str, nargs="+", required=True, help="Evaluation data files")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--max-length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--use-diffusion", action="store_true", help="Evaluate with diffusion")
    parser.add_argument(
        "--eval-generation", action="store_true", help="Evaluate generation quality"
    )
    parser.add_argument(
        "--num-samples", type=int, default=100, help="Number of samples for generation eval"
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = parser.parse_args()

    print("🌊 Mnemosyne Model Evaluation")
    print("=" * 50)

    # Load model
    device = torch.device(args.device)
    print(f"Loading model from {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint["config"]

    model = MnemosyneWithDiffusion(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Model loaded on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create dataloader
    dataloaders = create_dataloaders(
        train_paths=None,
        val_paths=args.data,
        tokenizer_name="gpt2",
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_workers=4,
        shuffle=False,
    )

    eval_dataloader = dataloaders["val"]

    # Evaluate perplexity
    print("\n📊 Evaluating perplexity...")
    perplexity_metrics = evaluate_perplexity(
        model=model, dataloader=eval_dataloader, device=device, use_diffusion=args.use_diffusion
    )

    print(f"\nPerplexity Metrics:")
    print(f"  Loss: {perplexity_metrics['loss']:.4f}")
    print(f"  Perplexity: {perplexity_metrics['perplexity']:.2f}")
    print(f"  Std Loss: {perplexity_metrics['std_loss']:.4f}")
    print(f"  Total Tokens: {perplexity_metrics['num_tokens']:,}")

    # Evaluate generation quality
    if args.eval_generation:
        print("\n🎨 Evaluating generation quality...")
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

        generation_metrics = evaluate_generation_quality(
            model=model, tokenizer=tokenizer, num_samples=args.num_samples, device=device
        )

        print(f"\nGeneration Quality Metrics:")
        print(f"  Unique Token Ratio: {generation_metrics['unique_token_ratio']:.3f}")
        print(f"  Unique Bigram Ratio: {generation_metrics['unique_bigram_ratio']:.3f}")
        print(f"  Unique Trigram Ratio: {generation_metrics['unique_trigram_ratio']:.3f}")

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
