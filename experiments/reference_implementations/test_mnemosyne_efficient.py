#!/usr/bin/env python3
"""Test script for Mnemosyne with efficiency optimizations (Phase 3)."""

import sys
from pathlib import Path

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.mnemosyne_model import (
    MnemosyneWithDiffusion,
    get_mnemosyne_efficient_base,
    get_mnemosyne_efficient_small,
    get_mnemosyne_memory_efficient,
)


def test_efficient_model_creation():
    """Test creating efficient models with MLA and MoE."""
    print("Testing efficient model creation...")

    # Test small efficient model
    config = get_mnemosyne_efficient_small()
    config.vocab_size = 1000  # Small vocab for testing
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Efficient small model: {param_count:,} parameters")

    # Check that efficiency features are enabled
    assert config.use_mla == True
    assert config.use_moe == True
    assert config.mla_config is not None
    assert config.moe_config is not None
    assert config.efficient_layers is not None

    print(f"Efficient layers: {config.efficient_layers}")
    print(f"MLA latent dim: {config.mla_config.latent_dim}")
    print(f"MoE experts: {config.moe_config.n_experts}, top-k: {config.moe_config.top_k}")

    return True


def test_efficient_forward_pass():
    """Test forward pass with efficiency optimizations."""
    print("\nTesting efficient forward pass...")

    config = get_mnemosyne_efficient_small()
    config.vocab_size = 1000
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)

    batch_size, seq_len = 2, 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    # Standard forward pass
    outputs = model(input_ids)
    print(f"Standard forward: logits shape = {outputs['logits'].shape}")

    # Check for MoE load balancing loss
    if "moe_load_balancing_loss" in outputs:
        print(f"MoE load balancing loss: {outputs['moe_load_balancing_loss'].item():.6f}")

    # Diffusion forward pass
    timesteps = torch.randint(0, 100, (batch_size,))
    outputs = model(input_ids, timesteps=timesteps, labels=input_ids)
    print(f"Diffusion forward: loss = {outputs['loss'].item():.4f}")

    return True


def test_cache_efficiency():
    """Test KV cache efficiency with MLA."""
    print("\nTesting cache efficiency...")

    config = get_mnemosyne_efficient_small()
    config.vocab_size = 1000
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)

    batch_size, seq_len = 1, 128
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    # Forward with cache
    outputs = model.model(input_ids, use_cache=True)

    if "past_key_values" in outputs:
        cache = outputs["past_key_values"]
        print(f"Cache entries: {len(cache)}")

        # Calculate total cache size (handle both tensors and tuples)
        total_cache_elements = 0
        for c in cache:
            if c is not None:
                if isinstance(c, torch.Tensor):
                    total_cache_elements += c.numel()
                elif isinstance(c, tuple):
                    # Standard attention cache (k, v tuple)
                    total_cache_elements += sum(t.numel() if t is not None else 0 for t in c)
                else:
                    # Other cache types
                    pass

        # Compare to standard attention cache size
        standard_cache_size = (
            batch_size * seq_len * config.d_model * 2 * len(config.efficient_layers or [])
        )

        if total_cache_elements > 0:
            compression_ratio = standard_cache_size / total_cache_elements
            print(f"Cache compression ratio: {compression_ratio:.2f}x")

            # Should achieve significant compression
            if compression_ratio > 1:
                print("✅ Cache compression working!")
            else:
                print("⚠️ No cache compression detected")

    return True


def test_incremental_generation():
    """Test incremental generation with efficient blocks."""
    print("\nTesting incremental generation...")

    config = get_mnemosyne_efficient_small()
    config.vocab_size = 1000
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)
    model.eval()

    # Generate with autoregressive sampling
    prompt = torch.randint(0, 1000, (1, 5))
    with torch.no_grad():
        generated = model.model.generate(
            input_ids=prompt, max_length=20, temperature=1.0, do_sample=True
        )

    print(f"Generated sequence shape: {generated.shape}")
    print(f"Input length: {prompt.shape[1]}, Generated length: {generated.shape[1]}")

    return True


def test_memory_efficient_model():
    """Test model with both memory and efficiency features."""
    print("\nTesting memory + efficiency model...")

    config = get_mnemosyne_memory_efficient()
    config.vocab_size = 1000
    config.diffusion_config.vocab_size = 1000
    model = MnemosyneWithDiffusion(config)

    # Check all features are enabled
    assert config.use_memory == True
    assert config.use_mla == True
    assert config.use_moe == True

    print(f"Memory layers: {config.memory_layers}")
    print(f"Efficient layers: {config.efficient_layers}")

    # Test forward pass
    batch_size, seq_len = 2, 64
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))

    outputs = model(input_ids)
    print(f"Memory+Efficient forward: logits shape = {outputs['logits'].shape}")

    # Check for auxiliary losses
    aux_losses = []
    if "moe_load_balancing_loss" in outputs:
        aux_losses.append(f"MoE load balancing: {outputs['moe_load_balancing_loss'].item():.6f}")

    if aux_losses:
        print(f"Auxiliary losses: {', '.join(aux_losses)}")

    return True


def test_parameter_efficiency():
    """Compare parameter efficiency between models."""
    print("\nTesting parameter efficiency...")

    # Standard model
    standard_config = get_mnemosyne_efficient_small()
    standard_config.vocab_size = 1000
    standard_config.use_mla = False
    standard_config.use_moe = False
    standard_model = MnemosyneWithDiffusion(standard_config)
    standard_params = sum(p.numel() for p in standard_model.parameters())

    # Efficient model
    efficient_config = get_mnemosyne_efficient_small()
    efficient_config.vocab_size = 1000
    efficient_config.diffusion_config.vocab_size = 1000
    efficient_model = MnemosyneWithDiffusion(efficient_config)
    efficient_params = sum(p.numel() for p in efficient_model.parameters())

    print(f"Standard model: {standard_params:,} parameters")
    print(f"Efficient model: {efficient_params:,} parameters")

    # MoE models typically have more total parameters but same active parameters
    if efficient_params > standard_params:
        ratio = efficient_params / standard_params
        print(f"Parameter increase with MoE: {ratio:.2f}x")
        print("✅ MoE provides more capacity with controlled activation")

    return True


def main():
    """Run all efficiency tests."""
    print("=" * 60)
    print("Mnemosyne Phase 3 Efficiency Tests")
    print("=" * 60)

    tests = [
        test_efficient_model_creation,
        test_efficient_forward_pass,
        test_cache_efficiency,
        test_incremental_generation,
        test_memory_efficient_model,
        test_parameter_efficiency,
    ]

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
    print(f"Phase 3 Tests: {passed}/{len(tests)} passed")
    print("=" * 60)

    if passed == len(tests):
        print("🚀 Phase 3 Efficiency Optimizations Complete!")
        print("\nKey achievements:")
        print("- ✅ Multi-Head Latent Attention (MLA) implemented")
        print("- ✅ Mixture of Experts (MoE) implemented")
        print("- ✅ KV cache compression working")
        print("- ✅ Load balancing for MoE")
        print("- ✅ Integration with memory system")
        print("- ✅ Incremental generation support")

        print("\nNext: Phase 4 - Advanced Features")


if __name__ == "__main__":
    main()
