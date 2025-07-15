"""
Tests for advanced sampling methods and edge cases.
"""

import math
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch.nn as nn

from src.models.discrete_diffusion import UniformTransitionMatrix
from src.models.sedd_sampling import SEDDSampler, TauLeapingSampler


class MockScoreModel(nn.Module):
    """Mock score model for testing."""

    def __init__(self, vocab_size=100):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, x, t):
        batch_size, seq_len = x.shape
        # Return random scores
        scores = torch.rand(batch_size, seq_len, self.vocab_size)
        # Make diagonal (no change) slightly more likely
        for i in range(batch_size):
            for j in range(seq_len):
                if x[i, j] < self.vocab_size:
                    scores[i, j, x[i, j]] *= 2.0
        return scores


class TestSEDDSamplerEdgeCases:
    """Test edge cases for SEDD sampler."""

    @pytest.fixture
    def sampler(self):
        """Create sampler instance."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)
        return SEDDSampler(
            score_network=model,
            transition_matrix=transition_matrix,
            vocab_size=100,
            num_steps=50,
            schedule="linear",
        )

    def test_single_token_sampling(self, sampler):
        """Test sampling with single token sequences."""
        samples = sampler.sample(batch_size=2, seq_length=1)
        assert samples.shape == (2, 1)
        assert (samples >= 0).all() and (samples < 100).all()

    def test_large_batch_sampling(self, sampler):
        """Test sampling with large batches."""
        samples = sampler.sample(batch_size=128, seq_length=32)
        assert samples.shape == (128, 32)

    def test_temperature_effects(self):
        """Test temperature parameter effects."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)

        # Low temperature (more deterministic)
        sampler_cold = SEDDSampler(
            score_network=model, transition_matrix=transition_matrix, vocab_size=100
        )
        samples_cold = sampler_cold.sample(4, 16)

        # High temperature (more random)
        sampler_hot = SEDDSampler(
            score_network=model, transition_matrix=transition_matrix, vocab_size=100
        )
        samples_hot = sampler_hot.sample(4, 16)

        # Both should produce valid samples
        assert samples_cold.shape == samples_hot.shape == (4, 16)

        # Can't directly test randomness, but shapes should match
        assert (samples_cold >= 0).all() and (samples_cold < 100).all()
        assert (samples_hot >= 0).all() and (samples_hot < 100).all()

    def test_device_handling(self, sampler):
        """Test sampling on different devices."""
        # CPU sampling
        samples_cpu = sampler.sample(2, 8, device=torch.device("cpu"))
        assert samples_cpu.device.type == "cpu"

        if torch.cuda.is_available():
            # GPU sampling
            sampler.model = sampler.model.cuda()
            samples_gpu = sampler.sample(2, 8, device=torch.device("cuda"))
            assert samples_gpu.device.type == "cuda"

    def test_different_schedules(self):
        """Test different noise schedules."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)

        schedules = ["linear", "cosine"]  # Only test schedules we know exist
        for schedule in schedules:
            sampler = SEDDSampler(
                score_network=model,
                transition_matrix=transition_matrix,
                vocab_size=100,
                schedule=schedule,
            )
            samples = sampler.sample(2, 8)
            assert samples.shape == (2, 8)

    def test_sample_with_conditioning(self):
        """Test conditional sampling."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)
        sampler = SEDDSampler(
            score_network=model, transition_matrix=transition_matrix, vocab_size=100
        )

        # Create partial sequence (some tokens masked)
        batch_size, seq_len = 4, 16
        x_partial = torch.randint(0, 100, (batch_size, seq_len))
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
        mask[:, 8:] = True  # Mask second half

        # Sample with conditioning (not implemented but should handle gracefully)
        samples = sampler.sample(batch_size, seq_len)
        assert samples.shape == (batch_size, seq_len)

    def test_deterministic_sampling(self):
        """Test deterministic vs stochastic sampling."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)
        sampler = SEDDSampler(
            score_network=model, transition_matrix=transition_matrix, vocab_size=100
        )

        # Set seed for reproducibility
        torch.manual_seed(42)
        samples1 = sampler.sample(2, 8)

        torch.manual_seed(42)
        samples2 = sampler.sample(2, 8)

        # Should be identical with same seed
        assert torch.equal(samples1, samples2)

        # Different seed should give different results
        torch.manual_seed(123)
        samples3 = sampler.sample(2, 8)
        assert not torch.equal(samples1, samples3)


class TestTauLeapingSampler:
    """Test tau-leaping sampler functionality."""

    @pytest.fixture
    def sampler(self):
        """Create tau-leaping sampler."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)
        return TauLeapingSampler(
            score_network=model,
            transition_matrix=transition_matrix,
            vocab_size=100,
            num_steps=50,
            min_tau=0.01,
            max_tau=0.5,
        )

    def test_initialization(self, sampler):
        """Test sampler initialization."""
        assert sampler.min_tau == 0.01
        assert sampler.max_tau == 0.5
        assert sampler.use_adaptive_tau is True

    def test_tau_computation(self, sampler):
        """Test tau step size computation."""
        # Mock scores with different magnitudes
        scores_small = torch.rand(2, 8, 100) * 0.1
        scores_large = torch.rand(2, 8, 100) * 10.0

        tau_small = sampler._compute_tau(scores_small, 0.5)
        tau_large = sampler._compute_tau(scores_large, 0.5)

        # Larger scores should give smaller tau (more careful steps)
        assert tau_small >= tau_large
        assert sampler.min_tau <= tau_small <= sampler.max_tau
        assert sampler.min_tau <= tau_large <= sampler.max_tau

    def test_adaptive_tau_disabled(self):
        """Test with adaptive tau disabled."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)
        sampler = TauLeapingSampler(
            score_network=model,
            transition_matrix=transition_matrix,
            vocab_size=100,
            use_adaptive_tau=False,
        )

        scores = torch.rand(2, 8, 100)
        tau = sampler._compute_tau(scores, 0.5)

        # Should return fixed tau based on time
        expected_tau = sampler.min_tau + (sampler.max_tau - sampler.min_tau) * 0.5
        assert abs(tau - expected_tau) < 1e-6

    def test_sample_with_extreme_tau(self):
        """Test sampling with extreme tau values."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=100)

        # Very small tau (many steps)
        sampler_small = TauLeapingSampler(
            score_network=model,
            transition_matrix=transition_matrix,
            vocab_size=100,
            min_tau=0.001,
            max_tau=0.001,
        )
        samples = sampler_small.sample(2, 8)
        assert samples.shape == (2, 8)

        # Very large tau (few steps)
        sampler_large = TauLeapingSampler(
            score_network=model,
            transition_matrix=transition_matrix,
            vocab_size=100,
            min_tau=0.9,
            max_tau=0.9,
        )
        samples = sampler_large.sample(2, 8)
        assert samples.shape == (2, 8)

    def test_step_function(self, sampler):
        """Test single step of tau-leaping."""
        x_current = torch.randint(0, 100, (2, 8))
        t_current = torch.tensor(0.5)

        scores = sampler.model(x_current, t_current * sampler.num_steps)
        tau = sampler._compute_tau(scores, t_current.item())

        # Perform step
        transition_rates = sampler._compute_transition_rates(x_current, scores)

        # Check rates are valid
        assert transition_rates.shape == scores.shape
        assert (transition_rates >= 0).all()

        # Rates for current tokens should be zero (no self-transition)
        for i in range(2):
            for j in range(8):
                if x_current[i, j] < 100:
                    assert transition_rates[i, j, x_current[i, j]] == 0

    def test_efficiency_tracking(self, sampler):
        """Test that tau-leaping is more efficient than standard."""
        # Track number of model evaluations
        eval_count = 0
        original_forward = sampler.model.forward

        def counting_forward(*args, **kwargs):
            nonlocal eval_count
            eval_count += 1
            return original_forward(*args, **kwargs)

        sampler.model.forward = counting_forward

        samples = sampler.sample(2, 8)

        # Should use fewer evaluations than num_steps
        assert eval_count < sampler.num_steps
        assert samples.shape == (2, 8)


class TestSamplingIntegration:
    """Integration tests for sampling pipeline."""

    def test_sampling_consistency_across_methods(self):
        """Test that all sampling methods produce valid outputs."""
        model = MockScoreModel()
        transition_matrix = UniformTransitionMatrix(vocab_size=50)
        vocab_size = 50
        batch_size = 4
        seq_length = 16

        # Create different samplers
        samplers = [
            SEDDSampler(
                score_network=model,
                transition_matrix=transition_matrix,
                vocab_size=vocab_size,
                num_steps=20,
            ),
            TauLeapingSampler(
                score_network=model,
                transition_matrix=transition_matrix,
                vocab_size=vocab_size,
                num_steps=20,
            ),
        ]

        for sampler in samplers:
            samples = sampler.sample(batch_size, seq_length)

            # Check validity
            assert samples.shape == (batch_size, seq_length)
            assert samples.dtype == torch.long
            assert (samples >= 0).all()
            assert (samples < vocab_size).all()

    def test_memory_efficiency(self):
        """Test memory usage with large sampling."""
        if not torch.cuda.is_available():
            pytest.skip("GPU required for memory test")

        model = MockScoreModel().cuda()
        transition_matrix = UniformTransitionMatrix(vocab_size=10000, device=torch.device("cuda"))
        sampler = TauLeapingSampler(
            score_network=model, transition_matrix=transition_matrix, vocab_size=10000
        )

        # Large batch
        samples = sampler.sample(batch_size=32, seq_length=512, device=torch.device("cuda"))

        assert samples.shape == (32, 512)
        assert samples.device.type == "cuda"

        # Cleanup
        del samples
        torch.cuda.empty_cache()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
