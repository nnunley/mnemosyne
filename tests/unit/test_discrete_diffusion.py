"""
Unit tests for discrete diffusion transition matrices.

Tests mathematical properties and correctness of Q_uniform and Q_absorb implementations.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from src.models.discrete_diffusion import (
    AbsorbingTransitionMatrix,
    DiscreteForwardProcess,
    UniformTransitionMatrix,
    create_transition_matrix,
)


class TestUniformTransitionMatrix:
    """Test the uniform transition matrix Q_uniform."""

    @pytest.fixture
    def uniform_matrix(self):
        """Create a small uniform transition matrix for testing."""
        return UniformTransitionMatrix(vocab_size=10, device=torch.device("cpu"))

    def test_matrix_properties(self, uniform_matrix):
        """Test that Q_uniform has required mathematical properties."""
        Q = uniform_matrix.Q
        vocab_size = uniform_matrix.vocab_size

        # Test non-negative off-diagonal entries
        off_diag_mask = ~torch.eye(vocab_size, dtype=torch.bool)
        assert (Q[off_diag_mask] >= 0).all(), "Off-diagonal entries must be non-negative"

        # Test columns sum to zero
        col_sums = Q.sum(dim=0)
        assert torch.allclose(
            col_sums, torch.zeros_like(col_sums), atol=1e-6
        ), f"Columns must sum to zero, got: {col_sums}"

        # Test specific structure for uniform matrix
        expected_off_diag = 1.0 / (vocab_size - 1)
        expected_diag = -1.0

        assert torch.allclose(
            Q[off_diag_mask], torch.full_like(Q[off_diag_mask], expected_off_diag)
        ), "Off-diagonal entries should be 1/(N-1)"

        diag_values = torch.diag(Q)
        assert torch.allclose(
            diag_values, torch.full_like(diag_values, expected_diag)
        ), "Diagonal entries should be -1"

    def test_matrix_exponential_single(self, uniform_matrix):
        """Test matrix exponential for single rate value."""
        rate = torch.tensor(0.5)
        result = uniform_matrix.matrix_exponential(rate)

        vocab_size = uniform_matrix.vocab_size
        N = vocab_size

        # Check shape
        assert result.shape == (N, N), f"Expected shape ({N}, {N}), got {result.shape}"

        # Check columns sum to 1 (probability conservation)
        col_sums = result.sum(dim=0)
        assert torch.allclose(
            col_sums, torch.ones_like(col_sums)
        ), f"Columns must sum to 1, got: {col_sums}"

        # Check non-negative entries
        assert (result >= 0).all(), "All entries must be non-negative"

        # Test specific values for uniform case
        exp_neg_rate = torch.exp(-rate)
        expected_diag = (1 + (N - 1) * exp_neg_rate) / N
        expected_off_diag = (1 - exp_neg_rate) / N

        diag_values = torch.diag(result)
        off_diag_mask = ~torch.eye(N, dtype=torch.bool)

        assert torch.allclose(
            diag_values, torch.full_like(diag_values, expected_diag)
        ), "Diagonal values incorrect"
        assert torch.allclose(
            result[off_diag_mask], torch.full_like(result[off_diag_mask], expected_off_diag)
        ), "Off-diagonal values incorrect"

    def test_matrix_exponential_batched(self, uniform_matrix):
        """Test matrix exponential for batched rates."""
        batch_size = 3
        rates = torch.tensor([0.1, 0.5, 1.0])
        result = uniform_matrix.matrix_exponential(rates)

        vocab_size = uniform_matrix.vocab_size
        N = vocab_size

        # Check shape
        assert result.shape == (
            batch_size,
            N,
            N,
        ), f"Expected shape ({batch_size}, {N}, {N}), got {result.shape}"

        # Check columns sum to 1 for each batch item
        col_sums = result.sum(dim=1)
        expected_sums = torch.ones(batch_size, N)
        assert torch.allclose(
            col_sums, expected_sums
        ), f"Columns must sum to 1 for each batch, got: {col_sums}"

        # Check non-negative entries
        assert (result >= 0).all(), "All entries must be non-negative"

        # Test that each batch item matches single computation
        for i in range(batch_size):
            single_result = uniform_matrix.matrix_exponential(rates[i])
            assert torch.allclose(
                result[i], single_result
            ), f"Batched result {i} doesn't match single computation"

    def test_stationary_distribution(self, uniform_matrix):
        """Test that stationary distribution is uniform."""
        stationary = uniform_matrix.get_stationary_distribution()
        vocab_size = uniform_matrix.vocab_size

        expected = torch.ones(vocab_size) / vocab_size
        assert torch.allclose(stationary, expected), "Stationary distribution should be uniform"

        # Test that stationary distribution satisfies πQ = 0
        Q = uniform_matrix.Q
        result = stationary @ Q
        assert torch.allclose(
            result, torch.zeros_like(result), atol=1e-6
        ), "Stationary distribution should satisfy πQ = 0"

    def test_limit_behavior(self, uniform_matrix):
        """Test behavior at rate limits."""
        vocab_size = uniform_matrix.vocab_size

        # Test t=0 (should be identity)
        result_zero = uniform_matrix.matrix_exponential(torch.tensor(0.0))
        identity = torch.eye(vocab_size)
        assert torch.allclose(
            result_zero, identity, atol=1e-6
        ), "At t=0, should get identity matrix"

        # Test t→∞ (should approach stationary distribution)
        result_large = uniform_matrix.matrix_exponential(torch.tensor(10.0))
        stationary = uniform_matrix.get_stationary_distribution()
        expected_limit = stationary.unsqueeze(0).expand(vocab_size, vocab_size)
        assert torch.allclose(
            result_large, expected_limit, atol=1e-3
        ), "At large t, should approach stationary distribution"


class TestAbsorbingTransitionMatrix:
    """Test the absorbing transition matrix Q_absorb."""

    @pytest.fixture
    def absorb_matrix(self):
        """Create a small absorbing transition matrix for testing."""
        return AbsorbingTransitionMatrix(vocab_size=10, mask_token_id=0, device=torch.device("cpu"))

    def test_matrix_properties(self, absorb_matrix):
        """Test that Q_absorb has required mathematical properties."""
        Q = absorb_matrix.Q
        vocab_size = absorb_matrix.vocab_size
        mask_idx = absorb_matrix.mask_token_id

        # Test non-negative off-diagonal entries
        off_diag_mask = ~torch.eye(vocab_size, dtype=torch.bool)
        assert (Q[off_diag_mask] >= 0).all(), "Off-diagonal entries must be non-negative"

        # Test columns sum to zero
        col_sums = Q.sum(dim=0)
        assert torch.allclose(
            col_sums, torch.zeros_like(col_sums), atol=1e-6
        ), f"Columns must sum to zero, got: {col_sums}"

        # Test specific structure for absorbing matrix
        for j in range(vocab_size):
            if j != mask_idx:
                # Non-mask tokens transition to mask
                assert Q[mask_idx, j] == 1.0, f"Q[{mask_idx}, {j}] should be 1.0"
                assert Q[j, j] == -1.0, f"Q[{j}, {j}] should be -1.0"

                # No other transitions
                for i in range(vocab_size):
                    if i != mask_idx and i != j:
                        assert Q[i, j] == 0.0, f"Q[{i}, {j}] should be 0.0"

        # Mask token doesn't leave mask state
        assert Q[mask_idx, mask_idx] == 0.0, f"Q[{mask_idx}, {mask_idx}] should be 0.0"

    def test_matrix_exponential_single(self, absorb_matrix):
        """Test matrix exponential for single rate value."""
        rate = torch.tensor(0.5)
        result = absorb_matrix.matrix_exponential(rate)

        vocab_size = absorb_matrix.vocab_size
        mask_idx = absorb_matrix.mask_token_id
        N = vocab_size

        # Check shape
        assert result.shape == (N, N), f"Expected shape ({N}, {N}), got {result.shape}"

        # Check columns sum to 1 (probability conservation)
        col_sums = result.sum(dim=0)
        assert torch.allclose(
            col_sums, torch.ones_like(col_sums)
        ), f"Columns must sum to 1, got: {col_sums}"

        # Check non-negative entries
        assert (result >= 0).all(), "All entries must be non-negative"

        # Test specific values for absorbing case
        exp_neg_rate = torch.exp(-rate)

        # Non-mask tokens decay to themselves
        for i in range(N):
            if i != mask_idx:
                assert torch.allclose(
                    result[i, i], exp_neg_rate
                ), f"Non-mask diagonal entry {i} should be exp(-rate)"

        # Transitions to mask token
        transition_prob = 1 - exp_neg_rate
        for i in range(N):
            if i != mask_idx:
                assert torch.allclose(
                    result[mask_idx, i], transition_prob
                ), f"Transition to mask from {i} should be 1-exp(-rate)"

        # Mask token stays in mask
        assert result[mask_idx, mask_idx] == 1.0, "Mask token should stay in mask"

    def test_stationary_distribution(self, absorb_matrix):
        """Test that stationary distribution concentrates on mask token."""
        stationary = absorb_matrix.get_stationary_distribution()
        vocab_size = absorb_matrix.vocab_size
        mask_idx = absorb_matrix.mask_token_id

        expected = torch.zeros(vocab_size)
        expected[mask_idx] = 1.0

        assert torch.allclose(
            stationary, expected
        ), "Stationary distribution should concentrate on mask token"

    def test_limit_behavior(self, absorb_matrix):
        """Test behavior at rate limits."""
        vocab_size = absorb_matrix.vocab_size
        mask_idx = absorb_matrix.mask_token_id

        # Test t=0 (should be identity)
        result_zero = absorb_matrix.matrix_exponential(torch.tensor(0.0))
        identity = torch.eye(vocab_size)
        assert torch.allclose(
            result_zero, identity, atol=1e-6
        ), "At t=0, should get identity matrix"

        # Test t→∞ (should approach absorbing state)
        result_large = absorb_matrix.matrix_exponential(torch.tensor(10.0))

        # All mass should be on mask token
        for i in range(vocab_size):
            if i != mask_idx:
                assert torch.allclose(
                    result_large[mask_idx, i], torch.tensor(1.0), atol=1e-3
                ), f"At large t, all mass from {i} should go to mask"
                assert torch.allclose(
                    result_large[i, i], torch.tensor(0.0), atol=1e-3
                ), f"At large t, no mass should remain in {i}"


class TestDiscreteForwardProcess:
    """Test the forward diffusion process."""

    @pytest.fixture
    def forward_process(self):
        """Create a forward process for testing."""
        transition_matrix = UniformTransitionMatrix(vocab_size=20)
        return DiscreteForwardProcess(transition_matrix, num_timesteps=100)

    def test_q_sample_shape(self, forward_process):
        """Test that q_sample returns correct shapes."""
        batch_size, seq_len = 4, 16
        vocab_size = 20

        x_start = torch.randint(0, vocab_size, (batch_size, seq_len))
        t = torch.randint(0, 100, (batch_size,))

        x_t = forward_process.q_sample(x_start, t)

        assert x_t.shape == x_start.shape, f"Expected shape {x_start.shape}, got {x_t.shape}"
        assert x_t.dtype == x_start.dtype, f"Expected dtype {x_start.dtype}, got {x_t.dtype}"

        # Check values are in valid range
        assert (x_t >= 0).all() and (
            x_t < vocab_size
        ).all(), "All token values should be in [0, vocab_size)"

    def test_q_sample_deterministic_limit(self, forward_process):
        """Test behavior at t=0 (should be identity)."""
        batch_size, seq_len = 2, 8
        vocab_size = 20

        x_start = torch.randint(0, vocab_size, (batch_size, seq_len))
        t = torch.zeros(batch_size, dtype=torch.long)  # t=0

        # At t=0, output should equal input (with high probability)
        # Set seed for reproducibility
        torch.manual_seed(42)
        x_t = forward_process.q_sample(x_start, t)

        # With uniform transitions at t=0, we get identity matrix
        # So output should exactly equal input
        assert torch.equal(x_t, x_start), "At t=0, should get exact identity"

    def test_noise_schedule(self, forward_process):
        """Test properties of the noise schedule."""
        betas = forward_process.betas
        alphas = forward_process.alphas
        alphas_cumprod = forward_process.alphas_cumprod

        # Test beta values are in [0, 1]
        assert (betas >= 0).all() and (betas <= 1).all(), "Betas should be in [0, 1]"

        # Test alphas = 1 - betas
        assert torch.allclose(alphas, 1 - betas), "Alphas should equal 1 - betas"

        # Test cumulative product is decreasing
        assert (
            alphas_cumprod[1:] <= alphas_cumprod[:-1]
        ).all(), "Cumulative alphas should be non-increasing"

        # Test starts at 1 and ends close to 0
        assert torch.allclose(
            alphas_cumprod[0], torch.tensor(1.0), atol=1e-3
        ), "Cumulative alphas should start at 1"
        assert alphas_cumprod[-1] < 0.5, "Cumulative alphas should end reasonably small"


class TestFactoryFunction:
    """Test the create_transition_matrix factory function."""

    def test_create_uniform(self):
        """Test creating uniform transition matrix."""
        vocab_size = 15
        matrix = create_transition_matrix("uniform", vocab_size)

        assert isinstance(matrix, UniformTransitionMatrix)
        assert matrix.vocab_size == vocab_size
        matrix.validate_matrix_properties()

    def test_create_absorb(self):
        """Test creating absorbing transition matrix."""
        vocab_size = 15
        mask_token_id = 3
        matrix = create_transition_matrix("absorb", vocab_size, mask_token_id)

        assert isinstance(matrix, AbsorbingTransitionMatrix)
        assert matrix.vocab_size == vocab_size
        assert matrix.mask_token_id == mask_token_id
        matrix.validate_matrix_properties()

    def test_invalid_matrix_type(self):
        """Test error handling for invalid matrix type."""
        with pytest.raises(ValueError, match="Unknown matrix type"):
            create_transition_matrix("invalid", 10)

    def test_absorb_missing_mask_token(self):
        """Test error handling when mask_token_id missing for absorb."""
        with pytest.raises(ValueError, match="mask_token_id required"):
            create_transition_matrix("absorb", 10)


class TestPropertyBasedTests:
    """Property-based tests using hypothesis-style random testing."""

    def test_transition_matrix_properties_uniform(self):
        """Test mathematical properties hold for various vocab sizes."""
        for vocab_size in [5, 10, 50, 100]:
            matrix = UniformTransitionMatrix(vocab_size)
            matrix.validate_matrix_properties()

            # Test stationary distribution
            stationary = matrix.get_stationary_distribution()
            Q = matrix.Q
            result = stationary @ Q
            assert torch.allclose(
                result, torch.zeros_like(result), atol=1e-5
            ), f"Stationary distribution failed for vocab_size={vocab_size}"

    def test_transition_matrix_properties_absorb(self):
        """Test mathematical properties hold for various configurations."""
        for vocab_size in [5, 10, 50]:
            for mask_token_id in [0, vocab_size // 2, vocab_size - 1]:
                matrix = AbsorbingTransitionMatrix(vocab_size, mask_token_id)
                matrix.validate_matrix_properties()

                # Test stationary distribution
                stationary = matrix.get_stationary_distribution()
                assert (
                    stationary[mask_token_id] == 1.0
                ), f"Absorbing state failed for vocab_size={vocab_size}, mask_id={mask_token_id}"
                assert stationary.sum() == 1.0, "Stationary distribution must sum to 1"

    def test_matrix_exponential_convergence(self):
        """Test that matrix exponential converges correctly."""
        matrix = UniformTransitionMatrix(vocab_size=10)

        # Test various rates
        rates = torch.tensor([0.001, 0.1, 1.0, 5.0, 10.0])

        for rate in rates:
            result = matrix.matrix_exponential(rate)

            # Check probability conservation
            row_sums = result.sum(dim=1)
            assert torch.allclose(
                row_sums, torch.ones_like(row_sums)
            ), f"Probability not conserved for rate={rate}"

            # Check non-negativity
            assert (result >= 0).all(), f"Negative probabilities for rate={rate}"

            # Check convergence to stationary distribution for large rates
            if rate > 5.0:
                stationary = matrix.get_stationary_distribution()
                expected = stationary.unsqueeze(0).expand(10, 10)
                assert torch.allclose(
                    result, expected, atol=1e-2
                ), f"Convergence failed for rate={rate}"


# Integration test
def test_end_to_end_discrete_diffusion():
    """Test complete discrete diffusion pipeline."""
    vocab_size = 100
    mask_token_id = 0
    batch_size, seq_len = 8, 32
    num_timesteps = 50

    # Create components
    transition_matrix = create_transition_matrix("uniform", vocab_size)
    forward_process = DiscreteForwardProcess(transition_matrix, num_timesteps=num_timesteps)

    # Create sample data
    x_start = torch.randint(1, vocab_size, (batch_size, seq_len))  # Avoid mask token
    t = torch.randint(0, num_timesteps, (batch_size,))

    # Forward sampling
    x_t = forward_process.q_sample(x_start, t)

    # Basic sanity checks
    assert x_t.shape == x_start.shape
    assert (x_t >= 0).all() and (x_t < vocab_size).all()

    # Test different time steps
    x_early = forward_process.q_sample(x_start, torch.zeros(batch_size, dtype=torch.long))
    x_late = forward_process.q_sample(
        x_start, torch.full((batch_size,), num_timesteps - 1, dtype=torch.long)
    )

    # Early steps should be closer to original
    # Late steps should be more noisy
    # This is a probabilistic test, so we use a reasonable threshold
    early_matches = (x_early == x_start).float().mean()
    late_matches = (x_late == x_start).float().mean()

    assert early_matches > late_matches, "Early timesteps should preserve more original tokens"
