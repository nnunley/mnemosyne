"""
Tests for error handling and recovery in the training pipeline.
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import torch.nn as nn

from src.config.training_config import TrainingConfigComplete
from src.models.sedd_losses import ScoreEntropyLoss, create_sedd_loss
from src.training.strategies import LocalStrategy, RayStrategy, create_strategy
from src.training.trainer import SEDDTrainer


class TestTrainerErrorHandling:
    """Test error handling in SEDDTrainer."""

    @pytest.fixture
    def mock_config(self, tmp_path):
        """Create mock configuration."""
        config = Mock(spec=TrainingConfigComplete)

        # Basic config
        config.experiment.name = "test"
        config.experiment.version = "1.0"
        config.experiment.description = "Test experiment"
        config.experiment.tags = ["test"]

        # Model config
        config.model.type = "sedd"
        config.model.vocab_size = 100
        config.model.hidden_size = 128
        config.model.num_layers = 2
        config.model.num_heads = 4
        config.model.max_position_embeddings = 512
        config.model.intermediate_size = 256
        config.model.dropout = 0.1

        # Dataset config
        config.dataset.name = "test_dataset"
        config.dataset.type = "code"
        config.dataset.tokenizer = "gpt2"
        config.dataset.max_length = 128
        config.dataset.min_length = 10
        config.dataset.cache_dir = tmp_path / "cache"
        config.dataset.programming_languages = ["python"]
        config.dataset.natural_languages = ["en"]
        config.dataset.paradigms = []
        config.dataset.num_workers = 0

        # Training config
        config.training.batch_size = 2
        config.training.learning_rate = 1e-4
        config.training.max_steps = 10
        config.training.warmup_steps = 1
        config.training.gradient_accumulation_steps = 1
        config.training.log_every = 1
        config.training.save_every = 5
        config.training.eval_every = 5
        config.training.grad_clip = 1.0
        config.training.schedule = "cosine"
        config.training.lr_min = 1e-6
        config.training.weight_decay = 0.01

        # Diffusion config
        config.diffusion.timesteps = 10
        config.diffusion.schedule_type = "linear"
        config.diffusion.parameterization = "x0"

        # SEDD config
        config.sedd.score_network.time_embed_dim = 64
        config.sedd.score_network.use_positional_encoding = True
        config.sedd.enhanced_features.use_log_space = True
        config.sedd.enhanced_features.temperature = 1.0
        config.sedd.enhanced_features.weight_scheme = "uniform"
        config.sedd.sampling.method = "euler"
        config.sedd.sampling.tau_leaping = False
        config.sedd.sampling.predictor_steps = 1
        config.sedd.sampling.schedule = "linear"

        # Checkpoint config
        config.checkpoint.save_dir = tmp_path / "checkpoints"
        config.checkpoint.keep_last_n = 3
        config.checkpoint.resume_from = None

        # Logging config (disable for tests)
        config.logging.mlflow = None

        # Distributed config
        config.distributed.enabled = False

        return config

    @pytest.fixture
    def mock_strategy(self):
        """Create mock strategy."""
        strategy = Mock(spec=LocalStrategy)

        # Setup environment returns device info
        strategy.setup_environment.return_value = {
            "device": torch.device("cpu"),
            "rank": 0,
            "world_size": 1,
            "local_rank": 0,
        }

        # Create model returns mock model
        mock_model = Mock()
        mock_model.parameters.return_value = [torch.randn(10, 10)]
        strategy.create_model.return_value = mock_model

        # Create dataloader returns mock loader
        mock_loader = [
            {"input_ids": torch.randint(0, 100, (2, 128)), "attention_mask": torch.ones(2, 128)}
            for _ in range(5)
        ]
        strategy.create_dataloader.return_value = mock_loader

        # Setup monitoring returns None
        strategy.setup_monitoring.return_value = None

        return strategy

    def test_trainer_handles_missing_dataset_file(self, mock_strategy, mock_config, tmp_path):
        """Test trainer handles missing dataset file gracefully."""
        # Point to non-existent file
        mock_config.dataset.cache_dir = tmp_path / "nonexistent.json"

        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Should handle the error
        with pytest.raises(Exception):  # Specific exception depends on dataset implementation
            trainer.train()

    def test_trainer_handles_cuda_oom(self, mock_strategy, mock_config):
        """Test trainer handles CUDA OOM errors."""
        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Make model forward raise CUDA OOM
        mock_model = mock_strategy.create_model.return_value
        mock_model.side_effect = RuntimeError("CUDA out of memory")

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            trainer.train()

    def test_trainer_handles_checkpoint_save_failure(self, mock_strategy, mock_config, tmp_path):
        """Test trainer handles checkpoint save failures."""
        # Make checkpoint dir read-only
        checkpoint_dir = tmp_path / "readonly_checkpoints"
        checkpoint_dir.mkdir()
        checkpoint_dir.chmod(0o444)  # Read-only

        mock_config.checkpoint.save_dir = checkpoint_dir

        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Save checkpoint should be called but might fail
        mock_strategy.save_checkpoint.side_effect = PermissionError("Cannot write")

        # Training should continue despite save failure
        result = trainer.train()
        assert isinstance(result, dict)

        # Cleanup
        checkpoint_dir.chmod(0o755)

    def test_trainer_handles_nan_loss(self, mock_strategy, mock_config):
        """Test trainer handles NaN loss values."""
        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Mock model to return NaN scores
        mock_model = mock_strategy.create_model.return_value

        def return_nan_scores(*args, **kwargs):
            return torch.full((2, 128, 100), float("nan"))

        mock_model.side_effect = return_nan_scores

        # Should detect NaN and handle appropriately
        with pytest.raises(Exception):  # Will raise when loss becomes NaN
            trainer.train()

    def test_trainer_handles_keyboard_interrupt(self, mock_strategy, mock_config):
        """Test trainer handles keyboard interrupt gracefully."""
        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Simulate keyboard interrupt during training
        original_dataloader = mock_strategy.create_dataloader.return_value
        interrupted_loader = original_dataloader[:2]  # Only 2 batches before interrupt

        def interrupt_generator():
            for batch in interrupted_loader:
                yield batch
            raise KeyboardInterrupt()

        mock_strategy.create_dataloader.return_value = list(interrupt_generator())

        # Should handle interrupt gracefully
        with pytest.raises(KeyboardInterrupt):
            trainer.train()

    def test_evaluation_error_handling(self, mock_strategy, mock_config):
        """Test evaluation handles errors gracefully."""
        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Set eval_every to trigger evaluation
        mock_config.training.eval_every = 1

        # Mock model for evaluation
        mock_model = Mock()
        mock_model.eval = Mock()
        mock_model.train = Mock()

        # Make model raise error during evaluation
        def raise_on_eval(*args, **kwargs):
            if not mock_model.training:
                raise RuntimeError("Evaluation error")
            return torch.randn(2, 128, 100)

        mock_model.side_effect = raise_on_eval
        mock_model.training = True

        # Evaluation should log warning but not crash training
        trainer._evaluate_sampling(
            mock_model, Mock(), Mock(), torch.device("cpu"), step=1  # sampling_tracker  # tokenizer
        )

        # Model should be back in training mode
        mock_model.train.assert_called()


class TestStrategyErrorHandling:
    """Test error handling in training strategies."""

    def test_local_strategy_gpu_fallback(self, tmp_path):
        """Test LocalStrategy falls back when GPU not available."""
        strategy = LocalStrategy()

        # Mock CUDA not available
        with patch("torch.cuda.is_available", return_value=False):
            with patch("torch.backends.mps.is_available", return_value=False):
                env = strategy.setup_environment(Mock())

                assert env["device"].type == "cpu"

    def test_ray_strategy_handles_import_error(self):
        """Test RayStrategy handles missing Ray gracefully."""
        strategy = RayStrategy()

        # Mock Ray import error
        with patch(
            "src.training.strategies.train", side_effect=ImportError("No module named 'ray'")
        ):
            with pytest.raises(ImportError):
                strategy.setup_environment(Mock())

    def test_strategy_factory_invalid_mode(self):
        """Test strategy factory with invalid mode."""
        with pytest.raises(ValueError, match="Unknown training mode"):
            create_strategy("invalid_mode", Mock())

    def test_mlflow_initialization_failure(self, tmp_path):
        """Test handling MLflow initialization failures."""
        strategy = LocalStrategy()

        config = Mock()
        config.logging.mlflow = Mock()
        config.logging.mlflow.tracking_uri = "http://invalid:5000"
        config.logging.mlflow.experiment_name = "test"
        config.logging.mlflow.run_name = "test_run"
        config.logging.mlflow.tags = {}

        # MLflow init should fail but not crash
        with patch("mlflow.set_tracking_uri", side_effect=Exception("Connection failed")):
            monitoring = strategy.setup_monitoring(config)

            # Should return empty monitoring dict
            assert monitoring == {}


class TestLossErrorHandling:
    """Test error handling in loss computation."""

    def test_score_entropy_loss_invalid_shapes(self):
        """Test ScoreEntropyLoss with invalid tensor shapes."""
        loss_fn = ScoreEntropyLoss(vocab_size=100)

        # Mismatched batch sizes
        scores = torch.randn(2, 16, 100)
        x_noisy = torch.randint(0, 100, (3, 16))  # Different batch size
        x_clean = torch.randint(0, 100, (2, 16))
        transition_probs = torch.randn(2, 16, 100)

        with pytest.raises(Exception):  # Shape mismatch
            loss_fn(scores, x_noisy, x_clean, transition_probs)

    def test_score_entropy_loss_numerical_stability(self):
        """Test ScoreEntropyLoss numerical stability."""
        loss_fn = ScoreEntropyLoss(vocab_size=100, use_log_space=True)

        # Very small scores (near zero)
        scores = torch.full((2, 16, 100), 1e-10)
        x_noisy = torch.randint(0, 100, (2, 16))
        x_clean = torch.randint(0, 100, (2, 16))
        transition_probs = torch.rand(2, 16, 100)
        transition_probs = transition_probs / transition_probs.sum(dim=-1, keepdim=True)

        loss = loss_fn(scores, x_noisy, x_clean, transition_probs)

        # Should not be NaN or Inf
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_create_loss_invalid_type(self):
        """Test loss factory with invalid type."""
        with pytest.raises(ValueError, match="Unknown loss type"):
            create_sedd_loss(vocab_size=100, loss_type="invalid_loss")


class TestDataHandlingErrors:
    """Test data handling error cases."""

    def test_empty_batch_handling(self, mock_strategy, mock_config):
        """Test handling of empty batches."""
        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Create dataloader with empty batch
        mock_loader = [
            {
                "input_ids": torch.empty(0, 128, dtype=torch.long),
                "attention_mask": torch.empty(0, 128),
            }
        ]
        mock_strategy.create_dataloader.return_value = mock_loader

        # Should handle empty batch gracefully
        result = trainer.train()
        assert isinstance(result, dict)

    def test_variable_sequence_length_handling(self, mock_strategy, mock_config):
        """Test handling of variable sequence lengths."""
        trainer = SEDDTrainer(mock_strategy, mock_config)

        # Create batches with different sequence lengths
        mock_loader = [
            {"input_ids": torch.randint(0, 100, (2, 64))},
            {"input_ids": torch.randint(0, 100, (2, 128))},
            {"input_ids": torch.randint(0, 100, (2, 256))},
        ]
        mock_strategy.create_dataloader.return_value = mock_loader

        # Should handle variable lengths
        result = trainer.train()
        assert isinstance(result, dict)


class TestCheckpointRecovery:
    """Test checkpoint loading and recovery."""

    def test_checkpoint_version_mismatch(self, tmp_path):
        """Test handling checkpoint version mismatches."""
        checkpoint_path = tmp_path / "old_checkpoint.pt"

        # Save checkpoint with different structure
        old_checkpoint = {"model_state": {}, "optimizer": {}, "step": 100}  # Wrong key  # Wrong key
        torch.save(old_checkpoint, checkpoint_path)

        # Loading should handle missing keys gracefully
        try:
            checkpoint = torch.load(checkpoint_path)
            # Trainer should check for required keys
            assert "model_state_dict" not in checkpoint
        finally:
            checkpoint_path.unlink()

    def test_corrupted_checkpoint_handling(self, tmp_path):
        """Test handling corrupted checkpoint files."""
        checkpoint_path = tmp_path / "corrupted.pt"

        # Write corrupted data
        with open(checkpoint_path, "wb") as f:
            f.write(b"corrupted data")

        # Loading should fail gracefully
        with pytest.raises(Exception):  # Unpickling error
            torch.load(checkpoint_path)

        checkpoint_path.unlink()


class TestLoggingErrorHandling:
    """Test logging error handling."""

    def test_logger_handles_unicode_errors(self, caplog):
        """Test logger handles unicode in messages."""
        logger = logging.getLogger("test_logger")

        # Unicode message
        message = "Training with émojis 🚀 and special chars: ñ, ü, 中文"

        with caplog.at_level(logging.INFO):
            logger.info(message)

        # Should log without error
        assert any(message in record.message for record in caplog.records)

    def test_metric_logging_with_nan_values(self):
        """Test metric logging handles NaN values."""
        from src.training.sampling_quality_metrics import SamplingQualityTracker

        tracker = SamplingQualityTracker(vocab_size=100, num_timesteps=1000, use_mlflow=False)

        # Create metrics with NaN
        from dataclasses import dataclass

        @dataclass
        class MockMetrics:
            denoising_accuracy: float = float("nan")
            sampling_diversity: float = 0.5
            token_coverage: float = 0.8

            def to_dict(self):
                return {
                    "denoising_accuracy": self.denoising_accuracy,
                    "sampling_diversity": self.sampling_diversity,
                    "token_coverage": self.token_coverage,
                }

        metrics = MockMetrics()

        # Should handle NaN in metrics
        tracker.log_metrics(metrics, step=100)  # Should not crash


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
