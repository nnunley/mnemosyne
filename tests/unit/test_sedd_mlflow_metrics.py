"""
Unit tests for SEDD-specific MLflow metrics tracking.
"""

from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.training.sedd_mlflow_metrics import SEDDMetrics, SEDDMLflowTracker, create_sedd_tracker


class TestSEDDMetrics:
    """Test SEDDMetrics dataclass functionality."""

    def test_metrics_creation(self):
        """Test creating SEDDMetrics instance."""
        metrics = SEDDMetrics(
            score_entropy=1.5,
            score_magnitude=0.8,
            ratio_accuracy=0.9,
            entropy_reduction=0.3,
            transition_entropy=2.1,
            stationary_distance=0.1,
            mixing_time_estimate=50.0,
            effective_sample_size=0.85,
            acceptance_rate=0.95,
            tau_leaping_efficiency=0.7,
            vocabulary_coverage=0.6,
            rare_token_score_accuracy=0.75,
            position_wise_entropy={0: 1.2, 1: 1.3, 2: 1.1},
            forward_kl_divergence=0.2,
            reverse_kl_divergence=0.15,
            path_straightness=0.9,
        )

        assert metrics.score_entropy == 1.5
        assert metrics.vocabulary_coverage == 0.6
        assert len(metrics.position_wise_entropy) == 3

    def test_metrics_to_dict(self):
        """Test converting metrics to dictionary."""
        metrics = SEDDMetrics(
            score_entropy=1.5,
            score_magnitude=0.8,
            ratio_accuracy=0.9,
            entropy_reduction=0.3,
            transition_entropy=2.1,
            stationary_distance=0.1,
            mixing_time_estimate=50.0,
            effective_sample_size=0.85,
            acceptance_rate=0.95,
            tau_leaping_efficiency=0.7,
            vocabulary_coverage=0.6,
            rare_token_score_accuracy=0.75,
            position_wise_entropy={0: 1.2, 1: 1.3, 15: 2.0},  # Test >10 positions
            forward_kl_divergence=0.2,
            reverse_kl_divergence=0.15,
            path_straightness=0.9,
        )

        metric_dict = metrics.to_dict()

        # Check basic metrics
        assert metric_dict["sedd.score_entropy"] == 1.5
        assert metric_dict["sedd.vocabulary_coverage"] == 0.6

        # Check position-wise entropy (only first 10)
        assert "sedd.position_0_entropy" in metric_dict
        assert "sedd.position_1_entropy" in metric_dict
        assert "sedd.position_15_entropy" not in metric_dict  # >10 not included


class TestSEDDMLflowTracker:
    """Test SEDDMLflowTracker functionality."""

    @pytest.fixture
    def tracker(self):
        """Create tracker instance."""
        return SEDDMLflowTracker(
            vocab_size=100,
            num_timesteps=1000,
            track_rare_tokens=True,
            rare_token_threshold=0.01,
            compute_mixing_time=True,
        )

    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        batch_size, seq_len, vocab_size = 4, 16, 100

        scores = torch.rand(batch_size, seq_len, vocab_size) + 0.1
        targets = torch.randint(0, vocab_size, (batch_size, seq_len))
        transition_probs = F.softmax(torch.rand(batch_size, seq_len, vocab_size), dim=-1)
        timesteps = torch.randint(0, 1000, (batch_size,))

        return {
            "scores": scores,
            "targets": targets,
            "transition_probs": transition_probs,
            "timesteps": timesteps,
        }

    def test_initialization(self, tracker):
        """Test tracker initialization."""
        assert tracker.vocab_size == 100
        assert tracker.num_timesteps == 1000
        assert tracker.track_rare_tokens is True
        assert tracker.rare_token_threshold == 0.01
        assert tracker.compute_mixing_time is True
        assert tracker.total_tokens == 0

    def test_compute_score_entropy_metrics(self, tracker, sample_data):
        """Test score entropy metrics computation."""
        metrics = tracker.compute_score_entropy_metrics(
            scores=sample_data["scores"],
            targets=sample_data["targets"],
            transition_probs=sample_data["transition_probs"],
            timesteps=sample_data["timesteps"],
        )

        assert "score_entropy" in metrics
        assert "score_magnitude" in metrics
        assert "ratio_accuracy" in metrics
        assert "entropy_reduction" in metrics

        assert 0 <= metrics["ratio_accuracy"] <= 1
        assert metrics["score_magnitude"] > 0

    def test_compute_transition_matrix_metrics(self, tracker):
        """Test transition matrix metrics computation."""
        # Create a simple transition matrix
        transition_matrix = torch.eye(100) * 0.9 + torch.ones(100, 100) * 0.001
        transition_matrix = transition_matrix / transition_matrix.sum(dim=0, keepdim=True)

        metrics = tracker.compute_transition_matrix_metrics(
            transition_matrix=transition_matrix, stationary_dist=None
        )

        assert "transition_entropy" in metrics
        assert "stationary_distance" in metrics
        assert "mixing_time_estimate" in metrics

        assert metrics["transition_entropy"] >= 0
        assert metrics["stationary_distance"] >= 0
        assert metrics["mixing_time_estimate"] >= 0

    def test_compute_transition_matrix_metrics_batched(self, tracker):
        """Test transition matrix metrics with batched input."""
        # Create batched transition matrices
        batch_size = 4
        transition_matrix = torch.eye(100).unsqueeze(0).repeat(batch_size, 1, 1)

        metrics = tracker.compute_transition_matrix_metrics(
            transition_matrix=transition_matrix, stationary_dist=None
        )

        # Should use first in batch
        assert isinstance(metrics["transition_entropy"], float)

    def test_compute_sampling_efficiency_metrics(self, tracker):
        """Test sampling efficiency metrics computation."""
        # Create sample trajectory
        trajectory = [torch.randint(0, 100, (4, 16)) for _ in range(10)]
        sampling_times = [0.001] * 10
        tau_values = [0.1, 0.2, 0.15, 0.1, 0.3, 0.2, 0.1, 0.15, 0.2, 0.25]

        metrics = tracker.compute_sampling_efficiency_metrics(
            sampling_trajectory=trajectory, sampling_times=sampling_times, tau_values=tau_values
        )

        assert "effective_sample_size" in metrics
        assert "acceptance_rate" in metrics
        assert "tau_leaping_efficiency" in metrics

        assert 0 <= metrics["effective_sample_size"] <= 1
        assert 0 <= metrics["acceptance_rate"] <= 1
        assert metrics["tau_leaping_efficiency"] > 0

    def test_compute_sampling_efficiency_metrics_no_tau(self, tracker):
        """Test sampling efficiency metrics without tau values."""
        trajectory = [torch.randint(0, 100, (4, 16))]
        sampling_times = [0.001]

        metrics = tracker.compute_sampling_efficiency_metrics(
            sampling_trajectory=trajectory, sampling_times=sampling_times, tau_values=None
        )

        assert metrics["tau_leaping_efficiency"] == 1.0
        assert metrics["acceptance_rate"] == 1.0  # Single step

    def test_compute_discrete_specific_metrics(self, tracker, sample_data):
        """Test discrete-specific metrics computation."""
        generated_samples = torch.randint(0, 50, (4, 16))  # Use only half vocab

        metrics = tracker.compute_discrete_specific_metrics(
            generated_samples=generated_samples,
            scores=sample_data["scores"],
            reference_samples=sample_data["targets"],
        )

        assert "vocabulary_coverage" in metrics
        assert "rare_token_score_accuracy" in metrics
        assert "position_wise_entropy" in metrics

        assert 0 <= metrics["vocabulary_coverage"] <= 1
        assert metrics["vocabulary_coverage"] <= 0.6  # Using only half vocab
        assert len(metrics["position_wise_entropy"]) <= 10

    def test_compute_discrete_specific_metrics_no_reference(self, tracker, sample_data):
        """Test discrete metrics without reference samples."""
        generated_samples = torch.randint(0, 100, (4, 16))

        metrics = tracker.compute_discrete_specific_metrics(
            generated_samples=generated_samples,
            scores=sample_data["scores"],
            reference_samples=None,
        )

        assert metrics["rare_token_score_accuracy"] == 0.0

    def test_compute_diffusion_path_metrics(self, tracker):
        """Test diffusion path metrics computation."""
        # Create forward and reverse trajectories
        forward_trajectory = [torch.randint(0, 100, (4, 16)) for _ in range(5)]
        reverse_trajectory = [torch.randint(0, 100, (4, 16)) for _ in range(5)]
        target_dist = torch.ones(100) / 100  # Uniform

        metrics = tracker.compute_diffusion_path_metrics(
            forward_trajectory=forward_trajectory,
            reverse_trajectory=reverse_trajectory,
            target_distribution=target_dist,
        )

        assert "forward_kl_divergence" in metrics
        assert "reverse_kl_divergence" in metrics
        assert "path_straightness" in metrics

        assert metrics["forward_kl_divergence"] >= 0
        assert metrics["reverse_kl_divergence"] >= 0
        assert 0 <= metrics["path_straightness"] <= 1

    def test_compute_diffusion_path_metrics_short_trajectory(self, tracker):
        """Test path metrics with short trajectories."""
        forward_trajectory = [torch.randint(0, 100, (4, 16))]
        reverse_trajectory = [torch.randint(0, 100, (4, 16))]

        metrics = tracker.compute_diffusion_path_metrics(
            forward_trajectory=forward_trajectory,
            reverse_trajectory=reverse_trajectory,
            target_distribution=None,
        )

        assert metrics["forward_kl_divergence"] == 0.0
        assert metrics["reverse_kl_divergence"] == 0.0
        assert metrics["path_straightness"] == 1.0

    @patch("mlflow.log_metrics")
    @patch("mlflow.log_artifact")
    def test_log_metrics(self, mock_log_artifact, mock_log_metrics, tracker):
        """Test metrics logging to MLflow."""
        metrics = SEDDMetrics(
            score_entropy=1.5,
            score_magnitude=0.8,
            ratio_accuracy=0.9,
            entropy_reduction=0.3,
            transition_entropy=2.1,
            stationary_distance=0.1,
            mixing_time_estimate=50.0,
            effective_sample_size=0.85,
            acceptance_rate=0.95,
            tau_leaping_efficiency=0.7,
            vocabulary_coverage=0.6,
            rare_token_score_accuracy=0.75,
            position_wise_entropy={0: 1.2, 1: 1.3},
            forward_kl_divergence=0.2,
            reverse_kl_divergence=0.15,
            path_straightness=0.9,
        )

        # Test regular logging
        tracker.log_metrics(metrics, step=100, log_artifacts=False)
        mock_log_metrics.assert_called_once()

        # Test with artifacts (every 5000 steps)
        tracker.log_metrics(metrics, step=5000, log_artifacts=True)
        assert mock_log_artifact.called

    def test_score_entropy_computation(self, tracker):
        """Test internal score entropy computation."""
        scores = torch.rand(4, 16, 100) + 0.1
        true_ratios = torch.rand(4, 16, 100) + 0.1

        entropy = tracker._compute_score_entropy(scores, true_ratios)
        assert isinstance(entropy, float)

    def test_estimate_stationary_distribution(self, tracker):
        """Test stationary distribution estimation."""
        # Create a simple transition matrix
        transition_matrix = torch.eye(100) * 0.9 + torch.ones(100, 100) * 0.001
        transition_matrix = transition_matrix / transition_matrix.sum(dim=0, keepdim=True)

        stationary = tracker._estimate_stationary_distribution(transition_matrix, num_iterations=10)

        assert stationary.shape == (100,)
        assert torch.allclose(stationary.sum(), torch.tensor(1.0))

    def test_estimate_mixing_time(self, tracker):
        """Test mixing time estimation."""
        # Identity matrix (no mixing)
        identity = torch.eye(100)
        mixing_time = tracker._estimate_mixing_time(identity)
        assert mixing_time == 1000.0  # Capped

        # Random matrix
        random_matrix = torch.rand(100, 100)
        random_matrix = random_matrix / random_matrix.sum(dim=0, keepdim=True)
        mixing_time = tracker._estimate_mixing_time(random_matrix)
        assert 0 <= mixing_time <= 1000

    def test_estimate_mixing_time_error_handling(self, tracker):
        """Test mixing time estimation with errors."""
        # Invalid matrix that might cause eigenvalue computation to fail
        invalid_matrix = torch.zeros(100, 100)
        mixing_time = tracker._estimate_mixing_time(invalid_matrix)
        # Zero matrix has eigenvalues of 0, spectral gap is 1.0
        # So mixing time should be 1/(1+eps) ≈ 1.0
        assert 0.9 <= mixing_time <= 1.1  # Allow small tolerance

    def test_update_token_frequencies(self, tracker):
        """Test token frequency tracking."""
        samples = torch.tensor([[0, 1, 2, 0, 1], [2, 3, 4, 0, 1]])

        tracker._update_token_frequencies(samples)

        assert tracker.total_tokens == 10
        assert tracker.token_counts[0] == 3
        assert tracker.token_counts[1] == 3
        assert tracker.token_counts[2] == 2
        assert tracker.token_counts[3] == 1
        assert tracker.token_counts[4] == 1

    def test_compute_rare_token_score_accuracy(self, tracker):
        """Test rare token accuracy computation."""
        # Setup token frequencies
        tracker.token_counts = torch.zeros(100)
        tracker.token_counts[:10] = 100  # Common tokens
        tracker.token_counts[90:] = 1  # Rare tokens
        tracker.total_tokens = 1010

        # Create scores and reference with rare tokens
        batch_size, seq_len = 4, 16
        scores = torch.rand(batch_size, seq_len, 100)
        reference = torch.zeros(batch_size, seq_len, dtype=torch.long)
        reference[0, :5] = 95  # Rare token

        # Make scores predict correctly for rare tokens
        scores[0, :5, 95] = 10.0

        accuracy = tracker._compute_rare_token_score_accuracy(scores, reference)
        assert 0 <= accuracy <= 1
        assert accuracy > 0  # Should have some correct predictions

    def test_compute_rare_token_score_accuracy_edge_cases(self, tracker):
        """Test rare token accuracy edge cases."""
        scores = torch.rand(4, 16, 100)
        reference = torch.randint(0, 100, (4, 16))

        # No tokens tracked yet
        accuracy = tracker._compute_rare_token_score_accuracy(scores, reference)
        assert accuracy == 0.0

        # Track some tokens but no rare ones
        tracker.token_counts[:] = 100
        tracker.total_tokens = 10000
        accuracy = tracker._compute_rare_token_score_accuracy(scores, reference)
        assert accuracy == 1.0  # No rare tokens


class TestFactoryFunction:
    """Test create_sedd_tracker factory function."""

    def test_create_with_defaults(self):
        """Test creating tracker with default config."""
        config = {}
        tracker = create_sedd_tracker(config)

        assert tracker.vocab_size == 50257  # Default
        assert tracker.num_timesteps == 1000  # Default
        assert tracker.track_rare_tokens is True

    def test_create_with_custom_config(self):
        """Test creating tracker with custom config."""
        config = {
            "vocab_size": 32000,
            "timesteps": 500,
            "track_rare_tokens": False,
            "rare_token_threshold": 0.05,
            "compute_mixing_time": False,
        }
        tracker = create_sedd_tracker(config)

        assert tracker.vocab_size == 32000
        assert tracker.num_timesteps == 500
        assert tracker.track_rare_tokens is False
        assert tracker.rare_token_threshold == 0.05
        assert tracker.compute_mixing_time is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
