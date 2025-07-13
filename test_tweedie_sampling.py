#!/usr/bin/env python3
"""
Test script for Tweedie sampling implementation.
This validates the SEDD sampling components.
"""

import torch
import torch.nn as nn

from src.models.diffusion import NoiseSchedule


class MockTransitionMatrix:
    """Mock transition matrix for testing."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size

    def matrix_exponential(self, t):
        """Mock matrix exponential computation."""
        batch_size = t.shape[0] if t.dim() > 0 else 1

        # Create uniform transition matrix for testing
        exp_matrix = torch.ones(batch_size, self.vocab_size, self.vocab_size) / self.vocab_size

        # Add some variation based on time
        t_val = t.mean() if t.dim() > 0 else t
        diagonal_boost = torch.exp(-t_val)

        for i in range(self.vocab_size):
            exp_matrix[:, i, i] = exp_matrix[:, i, i] + diagonal_boost * 0.5

        # Renormalize rows
        exp_matrix = exp_matrix / exp_matrix.sum(dim=-1, keepdim=True)

        return exp_matrix

    def get_stationary_distribution(self):
        """Return uniform stationary distribution."""
        return torch.ones(self.vocab_size) / self.vocab_size


class MockScoreNetwork(nn.Module):
    """Mock score network for testing."""

    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.linear = nn.Linear(vocab_size + 1, vocab_size)  # +1 for time

    def forward(self, input_ids, time, attention_mask=None):
        batch_size, seq_len = input_ids.shape

        # Create simple embeddings
        embeddings = torch.eye(self.vocab_size)[input_ids]  # One-hot

        # Add time as extra feature
        time_expanded = time.view(batch_size, 1, 1).expand(-1, seq_len, 1)
        features = torch.cat([embeddings, time_expanded], dim=-1)

        # Simple linear transformation
        scores = self.linear(features)
        scores = torch.nn.functional.softplus(scores)  # Ensure positive

        # Zero out self-scores
        mask_indices = input_ids.unsqueeze(-1)
        scores = scores.scatter(-1, mask_indices, 0.0)

        return scores


def test_discrete_tweedie():
    """Test discrete Tweedie denoising."""
    print("Testing Discrete Tweedie denoising...")

    vocab_size = 10
    batch_size, seq_len = 2, 5

    # Import after defining mock classes
    from src.models.sedd_sampling import DiscreteTweedie

    # Create mock components
    transition_matrix = MockTransitionMatrix(vocab_size)
    tweedie = DiscreteTweedie(transition_matrix, vocab_size)

    # Create test data
    x_t = torch.randint(0, vocab_size, (batch_size, seq_len))
    scores = torch.rand(batch_size, seq_len, vocab_size) + 0.1
    t = torch.tensor([0.5, 0.3])

    print(f"Input tokens: {x_t}")
    print(f"Scores shape: {scores.shape}")

    # Test deterministic denoising
    x_denoised = tweedie.denoise(x_t, scores, t, return_probs=False)
    print(f"Denoised tokens: {x_denoised}")
    assert x_denoised.shape == x_t.shape
    assert torch.all(x_denoised >= 0)
    assert torch.all(x_denoised < vocab_size)

    # Test probabilistic denoising
    x_sampled, probs = tweedie.denoise(x_t, scores, t, return_probs=True)
    print(f"Sampled tokens: {x_sampled}")
    print(f"Probability shape: {probs.shape}")

    # Check probability properties
    assert probs.shape == (batch_size, seq_len, vocab_size)
    prob_sums = probs.sum(dim=-1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5)

    print("✅ Discrete Tweedie test passed")


def test_tau_leaping():
    """Test τ-leaping sampler."""
    print("\nTesting τ-leaping sampler...")

    vocab_size = 8
    batch_size, seq_len = 2, 4

    from src.models.sedd_sampling import DiscreteTweedie, TauLeapingSampler

    # Create components
    transition_matrix = MockTransitionMatrix(vocab_size)
    tweedie = DiscreteTweedie(transition_matrix, vocab_size)
    tau_sampler = TauLeapingSampler(tweedie)

    # Test data
    x_t = torch.randint(0, vocab_size, (batch_size, seq_len))
    scores = torch.rand(batch_size, seq_len, vocab_size) + 0.1
    t = 0.8

    print(f"Input: {x_t}")

    # Test stochastic step
    x_next_stochastic = tau_sampler.step(x_t, scores, t, stochastic=True)
    print(f"After stochastic step: {x_next_stochastic}")
    assert x_next_stochastic.shape == x_t.shape

    # Test deterministic step
    x_next_deterministic = tau_sampler.step(x_t, scores, t, stochastic=False)
    print(f"After deterministic step: {x_next_deterministic}")
    assert x_next_deterministic.shape == x_t.shape

    print("✅ τ-leaping test passed")


def test_sedd_sampler():
    """Test complete SEDD sampler."""
    print("\nTesting SEDD sampler...")

    vocab_size = 12
    batch_size, seq_len = 2, 6

    from src.models.sedd_sampling import SEDDSampler

    # Create components
    score_network = MockScoreNetwork(vocab_size)
    transition_matrix = MockTransitionMatrix(vocab_size)

    # Create sampler with fewer steps for testing
    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=5,  # Small for testing
        sampler_type="tweedie",
        schedule="linear",
    )

    print(f"Sampler schedule: {sampler.schedule}")

    # Test unconditional sampling
    device = torch.device("cpu")
    samples = sampler.sample(batch_size, seq_len, device)
    print(f"Unconditional samples: {samples}")
    assert samples.shape == (batch_size, seq_len)
    assert torch.all(samples >= 0)
    assert torch.all(samples < vocab_size)

    # Test sampling with trajectory
    samples_traj, trajectory = sampler.sample(batch_size, seq_len, device, return_trajectory=True)
    print(f"Trajectory length: {len(trajectory)}")
    assert len(trajectory) == sampler.num_steps + 1  # Including initial state

    print("✅ SEDD sampler test passed")


def test_conditional_sampling():
    """Test conditional sampling with masking."""
    print("\nTesting conditional sampling...")

    vocab_size = 10
    batch_size, seq_len = 2, 8

    from src.models.sedd_sampling import SEDDSampler

    # Create components
    score_network = MockScoreNetwork(vocab_size)
    transition_matrix = MockTransitionMatrix(vocab_size)

    sampler = SEDDSampler(
        score_network=score_network,
        transition_matrix=transition_matrix,
        vocab_size=vocab_size,
        num_steps=3,  # Very small for testing
        sampler_type="tweedie",
    )

    # Create conditioning setup
    condition = torch.randint(0, vocab_size, (batch_size, seq_len))
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask[:, 4:] = True  # Fill second half

    print(f"Condition: {condition}")
    print(f"Mask (True=fill): {mask}")

    device = torch.device("cpu")
    conditional_samples = sampler.sample_conditional(condition, mask, device)

    print(f"Conditional samples: {conditional_samples}")

    # Check that conditioning is preserved
    preserved = torch.equal(conditional_samples[~mask], condition[~mask])
    print(f"Conditioning preserved: {preserved}")
    assert preserved, "Conditioning should be preserved in non-masked positions"

    # Check that masked positions changed (with some probability)
    # Note: this might occasionally fail due to randomness, but very unlikely
    changed_ratio = (conditional_samples[mask] != condition[mask]).float().mean()
    print(f"Changed ratio in masked positions: {changed_ratio:.3f}")
    # Don't assert this as it depends on randomness

    print("✅ Conditional sampling test passed")


def test_different_schedules():
    """Test different sampling schedules."""
    print("\nTesting sampling schedules...")

    vocab_size = 6

    from src.models.sedd_sampling import SEDDSampler

    score_network = MockScoreNetwork(vocab_size)
    transition_matrix = MockTransitionMatrix(vocab_size)

    schedules = ["linear", "cosine", "exponential"]

    for schedule in schedules:
        print(f"Testing {schedule} schedule...")

        sampler = SEDDSampler(
            score_network=score_network,
            transition_matrix=transition_matrix,
            vocab_size=vocab_size,
            num_steps=10,
            schedule=schedule,
        )

        # Check schedule properties
        sched = sampler.schedule
        print(f"  Schedule range: [{sched.min():.3f}, {sched.max():.3f}]")

        # Should start from 1.0 and end near 0.0
        assert abs(sched[0].item() - 1.0) < 1e-5
        assert sched[-1].item() < 0.1  # Close to 0 for exponential schedule

        # Should be monotonically decreasing
        assert torch.all(sched[:-1] >= sched[1:])

        # Test sampling works
        device = torch.device("cpu")
        samples = sampler.sample(1, 4, device)
        assert samples.shape == (1, 4)

    print("✅ Schedule tests passed")


if __name__ == "__main__":
    print("🧪 Testing SEDD Tweedie Sampling Implementation\n")

    try:
        test_discrete_tweedie()
        test_tau_leaping()
        test_sedd_sampler()
        test_conditional_sampling()
        test_different_schedules()

        print("\n🎉 All Tweedie sampling tests passed!")
        print("✅ Phase 3 implementation is ready for integration")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback

        traceback.print_exc()
        exit(1)
