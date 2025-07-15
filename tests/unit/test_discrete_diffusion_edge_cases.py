"""
Edge case and error handling tests for discrete diffusion components.
"""

import math
from unittest.mock import Mock, patch

import pytest
import torch

from src.models.discrete_diffusion import (
    AbsorbingTransitionMatrix,
    DiscreteForwardProcess,
    DiscreteTransitionMatrix,
    UniformTransitionMatrix,
    create_transition_matrix,
)


class TestTransitionMatrixEdgeCases:
    """Test edge cases for transition matrices."""

    def test_uniform_matrix_small_vocab(self):
        """Test uniform matrix with very small vocabulary."""
        matrix = UniformTransitionMatrix(vocab_size=2)

        Q = matrix.Q
        assert Q.shape == (2, 2)

        # Check matrix properties
        assert Q[0, 0] == -1.0
        assert Q[1, 1] == -1.0
        assert Q[0, 1] == 1.0
        assert Q[1, 0] == 1.0

        # Validate properties
        assert matrix.validate_matrix_properties()

    def test_uniform_matrix_large_vocab(self):
        """Test uniform matrix with large vocabulary."""
        vocab_size = 50000
        matrix = UniformTransitionMatrix(vocab_size=vocab_size)

        assert matrix.Q.shape == (vocab_size, vocab_size)

        # Check memory efficiency - matrix should be on correct device
        assert matrix.Q.device == matrix.device

    def test_absorbing_matrix_invalid_mask_token(self):
        """Test absorbing matrix with invalid mask token."""
        with pytest.raises(ValueError, match="mask_token_id .* must be in"):
            AbsorbingTransitionMatrix(vocab_size=100, mask_token_id=100)

        with pytest.raises(ValueError, match="mask_token_id .* must be in"):
            AbsorbingTransitionMatrix(vocab_size=100, mask_token_id=-1)

    def test_absorbing_matrix_edge_mask_tokens(self):
        """Test absorbing matrix with edge case mask tokens."""
        # Mask token at start
        matrix = AbsorbingTransitionMatrix(vocab_size=100, mask_token_id=0)
        assert matrix.validate_matrix_properties()

        # Mask token at end
        matrix = AbsorbingTransitionMatrix(vocab_size=100, mask_token_id=99)
        assert matrix.validate_matrix_properties()

    def test_matrix_exponential_extreme_rates(self):
        """Test matrix exponential with extreme rate values."""
        matrix = UniformTransitionMatrix(vocab_size=10)

        # Very small rate (should be close to identity)
        small_rate = torch.tensor(1e-8)
        exp_small = matrix.matrix_exponential(small_rate)
        identity = torch.eye(10, device=matrix.device)
        assert torch.allclose(exp_small, identity, atol=1e-6)

        # Very large rate (should approach stationary)
        large_rate = torch.tensor(100.0)
        exp_large = matrix.matrix_exponential(large_rate)
        # All entries should be close to 1/vocab_size
        expected = torch.ones(10, 10, device=matrix.device) / 10
        assert torch.allclose(exp_large, expected, atol=0.1)

    def test_matrix_exponential_batched_edge_cases(self):
        """Test batched matrix exponential edge cases."""
        matrix = UniformTransitionMatrix(vocab_size=5)

        # Empty batch
        rates = torch.tensor([])
        with pytest.raises(Exception):  # Should handle gracefully or raise
            matrix.matrix_exponential(rates)

        # Single element batch
        rates = torch.tensor([0.5])
        exp_single = matrix.matrix_exponential(rates)
        assert exp_single.shape == (1, 5, 5)

        # Large batch
        rates = torch.rand(1000)
        exp_large = matrix.matrix_exponential(rates)
        assert exp_large.shape == (1000, 5, 5)

    def test_transition_matrix_numerical_stability(self):
        """Test numerical stability of transition matrices."""
        matrix = UniformTransitionMatrix(vocab_size=1000)

        # Check that column sums are truly zero
        col_sums = matrix.Q.sum(dim=0)
        assert torch.allclose(col_sums, torch.zeros_like(col_sums), atol=1e-6)

        # Check matrix exponential preserves probability
        rates = torch.linspace(0, 10, 100)
        for rate in rates:
            exp_Q = matrix.matrix_exponential(rate)
            row_sums = exp_Q.sum(dim=1)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_get_transition_probs_edge_cases(self):
        """Test get_transition_probs with edge cases."""
        matrix = UniformTransitionMatrix(vocab_size=100)

        # Single token sequence
        x_clean = torch.tensor([[42]])
        x_noisy = torch.tensor([[43]])
        t = torch.tensor([0.5])

        probs = matrix.get_transition_probs(x_clean, x_noisy, t)
        assert probs.shape == (1, 1)
        assert 0 <= probs[0, 0] <= 1

        # All same tokens
        x_clean = torch.full((2, 10), 5)
        x_noisy = torch.full((2, 10), 5)
        t = torch.tensor([0.3, 0.7])

        probs = matrix.get_transition_probs(x_clean, x_noisy, t)
        assert probs.shape == (2, 10)
        # Diagonal transitions should have higher probability
        assert (probs > 0.5).all()


class TestDiscreteForwardProcessEdgeCases:
    """Test edge cases for DiscreteForwardProcess."""

    def test_invalid_schedule_type(self):
        """Test with invalid schedule type."""
        matrix = UniformTransitionMatrix(vocab_size=100)

        with pytest.raises(ValueError, match="Unknown schedule type"):
            DiscreteForwardProcess(transition_matrix=matrix, schedule_type="invalid_schedule")

    def test_extreme_beta_values(self):
        """Test with extreme beta values."""
        matrix = UniformTransitionMatrix(vocab_size=100)

        # Very small betas
        process = DiscreteForwardProcess(
            transition_matrix=matrix, beta_start=1e-10, beta_end=1e-9, num_timesteps=10
        )
        assert (process.betas > 0).all()
        assert (process.alphas_cumprod > 0.99).all()  # Should stay close to 1

        # Very large betas (clamped)
        process = DiscreteForwardProcess(
            transition_matrix=matrix,
            beta_start=0.5,
            beta_end=1.5,  # Will be clamped
            num_timesteps=10,
        )
        assert (process.betas <= 0.999).all()

    def test_single_timestep_process(self):
        """Test process with single timestep."""
        matrix = UniformTransitionMatrix(vocab_size=100)

        process = DiscreteForwardProcess(transition_matrix=matrix, num_timesteps=1)

        x_start = torch.randint(0, 100, (2, 10))
        t = torch.zeros(2, dtype=torch.long)

        x_noisy = process.q_sample(x_start, t)
        assert x_noisy.shape == x_start.shape

    def test_q_sample_edge_cases(self):
        """Test q_sample with edge cases."""
        matrix = UniformTransitionMatrix(vocab_size=10)
        process = DiscreteForwardProcess(transition_matrix=matrix)

        # Empty sequence
        x_start = torch.randint(0, 10, (2, 0))
        t = torch.randint(0, 1000, (2,))
        x_noisy = process.q_sample(x_start, t)
        assert x_noisy.shape == (2, 0)

        # Single batch
        x_start = torch.randint(0, 10, (1, 5))
        t = torch.tensor([500])
        x_noisy = process.q_sample(x_start, t)
        assert x_noisy.shape == (1, 5)

        # All same timestep
        x_start = torch.randint(0, 10, (4, 8))
        t = torch.full((4,), 750)
        x_noisy = process.q_sample(x_start, t)
        assert x_noisy.shape == (4, 8)

    def test_q_posterior_mean_variance_edge_cases(self):
        """Test posterior computation edge cases."""
        matrix = UniformTransitionMatrix(vocab_size=10)
        process = DiscreteForwardProcess(transition_matrix=matrix)

        x_start = torch.randint(0, 10, (2, 5))
        x_t = torch.randint(0, 10, (2, 5))

        # t = 0 (should clamp to valid range)
        t = torch.zeros(2, dtype=torch.long)
        mean, var = process.q_posterior_mean_variance(x_start, x_t, t)
        assert mean.shape[0] == 2  # Batch size preserved

        # t = max_timestep
        t = torch.full((2,), 999)
        mean, var = process.q_posterior_mean_variance(x_start, x_t, t)
        assert not torch.isnan(mean).any()
        assert not torch.isnan(var).any()

    def test_cosine_schedule_edge_behavior(self):
        """Test cosine schedule edge behavior."""
        matrix = UniformTransitionMatrix(vocab_size=100)

        process = DiscreteForwardProcess(
            transition_matrix=matrix, schedule_type="cosine", num_timesteps=1000
        )

        # Check schedule properties
        assert process.betas[0] < process.betas[-1]  # Should increase
        assert (process.betas >= 0).all()
        assert (process.betas < 1).all()
        assert (process.alphas_cumprod > 0).all()

        # Check specific values
        assert process.alphas_cumprod[0] > 0.99  # Start close to 1
        assert process.alphas_cumprod[-1] < 0.1  # End close to 0


class TestFactoryFunctionEdgeCases:
    """Test create_transition_matrix edge cases."""

    def test_invalid_matrix_type(self):
        """Test with invalid matrix type."""
        with pytest.raises(ValueError, match="Unknown matrix type"):
            create_transition_matrix("invalid_type", vocab_size=100)

    def test_missing_mask_token_for_absorb(self):
        """Test absorbing matrix without mask token."""
        with pytest.raises(ValueError, match="mask_token_id required"):
            create_transition_matrix("absorb", vocab_size=100)

    def test_device_handling(self):
        """Test proper device handling."""
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")

        matrix = create_transition_matrix("uniform", vocab_size=100, device=device)

        assert matrix.device == device
        assert matrix.Q.device == device


class TestNumericalEdgeCases:
    """Test numerical edge cases and stability."""

    def test_very_small_vocabulary(self):
        """Test with vocabulary size 1 (edge case)."""
        # This is a degenerate case but should not crash
        matrix = UniformTransitionMatrix(vocab_size=1)

        # Q should be [[0]] since there's nowhere to transition
        assert matrix.Q.shape == (1, 1)
        assert matrix.Q[0, 0] == 0  # Can't have -1 on diagonal with no off-diagonal

        # Forward process should still work
        process = DiscreteForwardProcess(transition_matrix=matrix)
        x = torch.zeros(2, 5, dtype=torch.long)  # All tokens are 0
        t = torch.randint(0, 1000, (2,))

        x_noisy = process.q_sample(x, t)
        assert (x_noisy == 0).all()  # Should stay at token 0

    def test_gpu_cpu_consistency(self):
        """Test consistency between CPU and GPU computations."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")

        vocab_size = 100

        # CPU version
        cpu_matrix = UniformTransitionMatrix(vocab_size=vocab_size, device=torch.device("cpu"))
        cpu_rate = torch.tensor(0.5)
        cpu_exp = cpu_matrix.matrix_exponential(cpu_rate)

        # GPU version
        gpu_matrix = UniformTransitionMatrix(vocab_size=vocab_size, device=torch.device("cuda"))
        gpu_rate = torch.tensor(0.5, device="cuda")
        gpu_exp = gpu_matrix.matrix_exponential(gpu_rate)

        # Compare
        assert torch.allclose(cpu_exp, gpu_exp.cpu(), atol=1e-5)

    def test_dtype_consistency(self):
        """Test that dtypes are handled consistently."""
        matrix = UniformTransitionMatrix(vocab_size=100)

        # Different dtype inputs
        rate_float32 = torch.tensor(0.5, dtype=torch.float32)
        rate_float64 = torch.tensor(0.5, dtype=torch.float64)

        exp32 = matrix.matrix_exponential(rate_float32)
        exp64 = matrix.matrix_exponential(rate_float64)

        # Results should be close despite different input dtypes
        assert torch.allclose(exp32, exp64.float(), atol=1e-5)


class TestMemoryEfficiency:
    """Test memory efficiency for large-scale operations."""

    def test_large_batch_processing(self):
        """Test processing large batches efficiently."""
        if not torch.cuda.is_available():
            pytest.skip("GPU recommended for large batch test")

        vocab_size = 10000
        batch_size = 128
        seq_len = 512

        matrix = UniformTransitionMatrix(vocab_size=vocab_size, device=torch.device("cuda"))
        process = DiscreteForwardProcess(transition_matrix=matrix)

        # Large batch sampling
        x_start = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")
        t = torch.randint(0, 1000, (batch_size,), device="cuda")

        # Should not OOM
        x_noisy = process.q_sample(x_start, t)
        assert x_noisy.shape == (batch_size, seq_len)

        # Check memory is released
        del x_noisy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
