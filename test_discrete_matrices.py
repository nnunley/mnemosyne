#!/usr/bin/env python3
"""
Test script for discrete transition matrices implementation.
This validates the SEDD discrete diffusion components.
"""

import numpy as np
import torch

from src.models.diffusion import NoiseSchedule


def test_transition_matrix_properties():
    """Test mathematical properties of transition matrices."""
    print("Testing transition matrix properties...")

    vocab_size = 10

    # Test Q_uniform
    schedule_uniform = NoiseSchedule(timesteps=100, schedule_type="uniform", vocab_size=vocab_size)

    Q_uniform = schedule_uniform.get_transition_matrix()
    print(f"Q_uniform shape: {Q_uniform.shape}")

    # Check Q_uniform properties
    # Columns should sum to 0 (generator matrix property)
    col_sums = Q_uniform.sum(dim=0)
    print(f"Q_uniform column sums (should be ~0): {col_sums}")
    assert torch.allclose(col_sums, torch.zeros(vocab_size), atol=1e-6)

    # Check diagonal elements are -1
    diag_elements = torch.diag(Q_uniform)
    print(f"Q_uniform diagonal (should be -1): {diag_elements}")
    assert torch.allclose(diag_elements, -torch.ones(vocab_size), atol=1e-6)

    # Check off-diagonal elements are 1/(N-1)
    expected_off_diag = 1.0 / (vocab_size - 1)
    for i in range(vocab_size):
        for j in range(vocab_size):
            if i != j:
                assert abs(Q_uniform[i, j].item() - expected_off_diag) < 1e-6

    print("✅ Q_uniform properties verified")

    # Test Q_absorb
    schedule_absorb = NoiseSchedule(timesteps=100, schedule_type="absorb", vocab_size=vocab_size)

    Q_absorb = schedule_absorb.get_transition_matrix()
    print(f"Q_absorb shape: {Q_absorb.shape}")

    # Check Q_absorb properties
    mask_idx = vocab_size - 1

    # Non-mask diagonal elements should be -1
    for i in range(mask_idx):
        assert abs(Q_absorb[i, i].item() - (-1.0)) < 1e-6

    # Transitions to mask should be 1 for non-mask tokens
    for i in range(mask_idx):
        assert abs(Q_absorb[i, mask_idx].item() - 1.0) < 1e-6

    # Mask token should be absorbing (no transitions out)
    for j in range(vocab_size):
        if j != mask_idx:
            assert abs(Q_absorb[mask_idx, j].item()) < 1e-6

    print("✅ Q_absorb properties verified")


def test_transition_probabilities():
    """Test computation of exp(σ(t) * Q)."""
    print("\nTesting transition probability computation...")

    vocab_size = 5
    schedule = NoiseSchedule(timesteps=10, schedule_type="uniform", vocab_size=vocab_size)

    # Test single timestep
    t = torch.tensor(5)
    trans_probs = schedule.compute_transition_probs(t)
    print(f"Transition probs shape: {trans_probs.shape}")

    # Probabilities should sum to 1 along rows
    row_sums = trans_probs.sum(dim=-1)
    print(f"Row sums (should be 1): {row_sums}")
    assert torch.allclose(row_sums, torch.ones(vocab_size), atol=1e-5)

    # All probabilities should be non-negative
    assert torch.all(trans_probs >= 0)

    print("✅ Transition probabilities verified")

    # Test batched timesteps
    t_batch = torch.tensor([2, 5, 8])
    trans_probs_batch = schedule.compute_transition_probs(t_batch)
    print(f"Batched transition probs shape: {trans_probs_batch.shape}")

    # Check each batch element
    for i in range(len(t_batch)):
        row_sums = trans_probs_batch[i].sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones(vocab_size), atol=1e-5)
        assert torch.all(trans_probs_batch[i] >= 0)

    print("✅ Batched transition probabilities verified")


def test_discrete_forward_diffusion():
    """Test discrete forward diffusion process."""
    print("\nTesting discrete forward diffusion...")

    vocab_size = 8
    batch_size = 3
    seq_len = 5

    schedule = NoiseSchedule(timesteps=50, schedule_type="uniform", vocab_size=vocab_size)

    # Create clean tokens
    x0 = torch.randint(0, vocab_size, (batch_size, seq_len))
    print(f"Clean tokens shape: {x0.shape}")
    print(f"Clean tokens:\n{x0}")

    # Apply forward diffusion
    t = torch.tensor(10)
    x_t = schedule.discrete_forward_diffusion(x0, t)
    print(f"Noisy tokens shape: {x_t.shape}")
    print(f"Noisy tokens:\n{x_t}")

    # Check output shape and token ranges
    assert x_t.shape == x0.shape
    assert torch.all(x_t >= 0)
    assert torch.all(x_t < vocab_size)

    # At early timesteps, should be similar to x0
    t_early = torch.tensor(1)
    x_t_early = schedule.discrete_forward_diffusion(x0, t_early)
    similarity_early = (x_t_early == x0).float().mean()
    print(f"Similarity at t=1: {similarity_early:.3f}")

    # At late timesteps, should be more random
    t_late = torch.tensor(45)
    x_t_late = schedule.discrete_forward_diffusion(x0, t_late)
    similarity_late = (x_t_late == x0).float().mean()
    print(f"Similarity at t=45: {similarity_late:.3f}")

    # Should have less similarity at later timesteps
    assert similarity_early >= similarity_late

    print("✅ Discrete forward diffusion verified")


def test_absorbing_schedule():
    """Test absorbing schedule with MASK token."""
    print("\nTesting absorbing schedule...")

    vocab_size = 6
    mask_idx = vocab_size - 1
    batch_size = 2
    seq_len = 4

    schedule = NoiseSchedule(timesteps=30, schedule_type="absorb", vocab_size=vocab_size)

    # Create tokens without MASK initially
    x0 = torch.randint(0, mask_idx, (batch_size, seq_len))
    print(f"Initial tokens (no MASK): {x0}")

    # Apply forward diffusion at late timestep
    t_late = torch.tensor(25)
    x_t = schedule.discrete_forward_diffusion(x0, t_late)
    print(f"Tokens after diffusion: {x_t}")

    # Should have many MASK tokens at late timesteps
    mask_ratio = (x_t == mask_idx).float().mean()
    print(f"MASK ratio at t=25: {mask_ratio:.3f}")

    # At very late timesteps, most should be MASK
    assert mask_ratio > 0.1  # Some masking should occur

    print("✅ Absorbing schedule verified")


def test_compatibility_with_continuous():
    """Test that continuous schedules still work."""
    print("\nTesting backward compatibility...")

    # Test linear schedule
    schedule_linear = NoiseSchedule(timesteps=100, schedule_type="linear")
    betas = schedule_linear.get_betas()
    alphas = schedule_linear.get_alphas()
    alpha_bar = schedule_linear.get_alpha_bar()

    assert betas.shape == (100,)
    assert alphas.shape == (100,)
    assert alpha_bar.shape == (100,)
    print("✅ Linear schedule still works")

    # Test cosine schedule
    schedule_cosine = NoiseSchedule(timesteps=100, schedule_type="cosine")
    betas_cos = schedule_cosine.get_betas()
    assert betas_cos.shape == (100,)
    print("✅ Cosine schedule still works")

    # Test continuous forward diffusion
    x0 = torch.randn(2, 3, 16)  # Continuous data
    t = torch.tensor([10, 20])
    x_t, noise = schedule_linear.forward_diffusion(x0, t)
    assert x_t.shape == x0.shape
    assert noise.shape == x0.shape
    print("✅ Continuous forward diffusion still works")


if __name__ == "__main__":
    print("🧪 Testing SEDD Discrete Transition Matrices\n")

    try:
        test_transition_matrix_properties()
        test_transition_probabilities()
        test_discrete_forward_diffusion()
        test_absorbing_schedule()
        test_compatibility_with_continuous()

        print("\n🎉 All tests passed!")
        print("✅ Phase 1 implementation is ready for integration")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
