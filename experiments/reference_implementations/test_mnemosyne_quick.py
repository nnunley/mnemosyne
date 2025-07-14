#!/usr/bin/env python3
"""Quick test script for Mnemosyne implementation."""

import sys
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.mnemosyne_model import MnemosyneConfig, MnemosyneWithDiffusion, get_mnemosyne_small


def test_basic_model():
    """Test basic model creation and forward pass."""
    print("Testing basic model...")

    # Create small model
    config = get_mnemosyne_small()
    config.vocab_size = 1000  # Small vocab for testing
    # Update diffusion config to match
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)

    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Test forward pass
    batch_size, seq_len = 2, 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    # Standard LM forward
    outputs = model(input_ids)
    print(f"Standard forward pass: logits shape = {outputs['logits'].shape}")

    # Diffusion forward
    timesteps = torch.randint(0, 100, (batch_size,))
    outputs = model(input_ids, timesteps=timesteps, labels=input_ids)
    print(f"Diffusion forward pass: loss = {outputs['loss'].item():.4f}")

    return True


def test_memory_integration():
    """Test model with memory enabled."""
    print("\nTesting memory integration...")

    config = MnemosyneConfig(
        vocab_size=1000, d_model=256, n_heads=8, n_layers=4, use_memory=True, memory_layers=[1, 3]
    )

    model = MnemosyneWithDiffusion(config)
    print(f"Model with memory created: {len(model.model.memory_layers)} memory layers")

    # Test forward pass
    input_ids = torch.randint(0, 1000, (2, 64))
    outputs = model(input_ids)
    print(f"Memory-enhanced forward pass: output shape = {outputs['logits'].shape}")

    return True


def test_generation():
    """Test generation capabilities."""
    print("\nTesting generation...")

    config = get_mnemosyne_small()
    config.vocab_size = 1000
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)
    model.eval()

    # Test autoregressive generation
    prompt = torch.randint(0, 1000, (1, 5))
    with torch.no_grad():
        generated = model.model.generate(
            input_ids=prompt, max_length=20, temperature=1.0, do_sample=True
        )

    print(f"Generated sequence shape: {generated.shape}")

    # Test diffusion sampling
    with torch.no_grad():
        samples = model.sample(num_samples=2, seq_length=16, temperature=1.0)

    print(f"Diffusion samples shape: {samples.shape}")

    return True


def test_training_step():
    """Test a single training step."""
    print("\nTesting training step...")

    config = get_mnemosyne_small()
    config.vocab_size = 1000
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Create batch
    batch_size, seq_len = 4, 64
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    # Forward with diffusion
    timesteps = torch.randint(0, 100, (batch_size,))
    x_t = model.diffusion.q_sample(input_ids, timesteps)
    model._x_t_cached = x_t

    outputs = model(x_t, timesteps=timesteps, labels=input_ids)
    loss = outputs["loss"]

    # Backward
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad()

    if hasattr(model, "_x_t_cached"):
        delattr(model, "_x_t_cached")

    print(f"Training step completed: loss = {loss.item():.4f}, grad_norm = {grad_norm:.4f}")

    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("Mnemosyne Quick Tests")
    print("=" * 60)

    tests = [test_basic_model, test_memory_integration, test_generation, test_training_step]

    passed = 0
    for test in tests:
        try:
            if test():
                passed += 1
                print(f"✅ {test.__name__} passed")
        except Exception as e:
            print(f"❌ {test.__name__} failed: {e}")
            import traceback

            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"Tests: {passed}/{len(tests)} passed")
    print("=" * 60)


if __name__ == "__main__":
    main()
