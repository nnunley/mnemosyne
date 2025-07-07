"""
Test cases for the training script functionality.
Following TDD approach - these tests will initially fail.
"""

import torch
from pathlib import Path

from src.training.trainer import MercuryTrainer
from src.models.mercury import MercuryModel
from src.training.dataset import CodeDataset


class TestMercuryTrainer:
    """Test cases for Mercury model trainer."""

    def test_trainer_init_with_defaults(self):
        """Test that trainer initializes with reasonable defaults."""
        trainer = MercuryTrainer()

        assert trainer.learning_rate == 1e-4
        assert trainer.batch_size == 8
        assert trainer.num_epochs == 10
        assert trainer.device == "cpu"  # Default to CPU for testing
        assert trainer.log_interval == 100

    def test_trainer_init_with_custom_params(self):
        """Test initialization with custom parameters."""
        trainer = MercuryTrainer(
            learning_rate=5e-4,
            batch_size=16,
            num_epochs=20,
            device="cuda",
            log_interval=50,
        )

        assert trainer.learning_rate == 5e-4
        assert trainer.batch_size == 16
        assert trainer.num_epochs == 20
        assert trainer.device == "cuda"
        assert trainer.log_interval == 50

    def test_trainer_setup_model_and_dataset(self):
        """Test that trainer can set up model and dataset."""
        trainer = MercuryTrainer(batch_size=4)

        # Should be able to set up dataset first
        trainer.setup_dataset(max_samples=10, max_length=64)
        assert trainer.dataset is not None
        assert isinstance(trainer.dataset, CodeDataset)
        assert trainer.train_dataloader is not None

        # Should be able to set up model (auto-infer vocab size)
        trainer.setup_model(d_model=64, num_layers=2)
        assert trainer.model is not None
        assert isinstance(trainer.model, MercuryModel)

    def test_trainer_setup_optimizer(self):
        """Test that trainer sets up optimizer correctly."""
        trainer = MercuryTrainer(learning_rate=1e-3)
        trainer.setup_dataset(max_samples=5, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2)

        trainer.setup_optimizer()

        assert trainer.optimizer is not None
        assert trainer.optimizer.param_groups[0]["lr"] == 1e-3

    def test_trainer_single_training_step(self):
        """Test that trainer can perform a single training step."""
        trainer = MercuryTrainer(batch_size=2)
        trainer.setup_dataset(max_samples=5, max_length=32)
        trainer.setup_model(
            d_model=64, num_layers=2, timesteps=10
        )  # Auto-infer vocab size
        trainer.setup_optimizer()

        # Get a batch
        batch = next(iter(trainer.train_dataloader))

        # Perform training step
        loss = trainer.training_step(batch)

        assert isinstance(loss, torch.Tensor)
        assert loss.item() > 0
        assert loss.requires_grad

    def test_trainer_validation_step(self):
        """Test that trainer can perform validation."""
        trainer = MercuryTrainer(batch_size=2)
        trainer.setup_dataset(max_samples=5, max_length=32)
        trainer.setup_model(
            d_model=64, num_layers=2, timesteps=10
        )  # Auto-infer vocab size

        # Get a batch
        batch = next(iter(trainer.train_dataloader))

        # Perform validation step
        with torch.no_grad():
            val_loss = trainer.validation_step(batch)

        assert isinstance(val_loss, torch.Tensor)
        assert val_loss.item() > 0
        assert not val_loss.requires_grad

    def test_trainer_save_checkpoint(self):
        """Test that trainer can save model checkpoints."""
        trainer = MercuryTrainer()
        trainer.setup_dataset(max_samples=5, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2)
        trainer.setup_optimizer()

        # Create temporary checkpoint path
        checkpoint_path = Path("test_checkpoint.pt")

        try:
            trainer.save_checkpoint(checkpoint_path, epoch=5, loss=0.5)

            # Check that checkpoint file exists
            assert checkpoint_path.exists()

            # Check that checkpoint contains expected keys
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            assert "model_state_dict" in checkpoint
            assert "optimizer_state_dict" in checkpoint
            assert "epoch" in checkpoint
            assert "loss" in checkpoint
            assert checkpoint["epoch"] == 5
            assert checkpoint["loss"] == 0.5

        finally:
            # Clean up
            if checkpoint_path.exists():
                checkpoint_path.unlink()

    def test_trainer_load_checkpoint(self):
        """Test that trainer can load model checkpoints."""
        trainer = MercuryTrainer()
        trainer.setup_dataset(max_samples=5, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2)
        trainer.setup_optimizer()

        # Create and save a checkpoint
        checkpoint_path = Path("test_checkpoint.pt")
        trainer.save_checkpoint(checkpoint_path, epoch=10, loss=0.3)

        try:
            # Create new trainer and load checkpoint
            new_trainer = MercuryTrainer()
            new_trainer.setup_dataset(max_samples=5, max_length=32)
            new_trainer.setup_model(d_model=64, num_layers=2)
            new_trainer.setup_optimizer()

            epoch, loss = new_trainer.load_checkpoint(checkpoint_path)

            assert epoch == 10
            assert loss == 0.3

        finally:
            # Clean up
            if checkpoint_path.exists():
                checkpoint_path.unlink()

    def test_trainer_train_epoch(self):
        """Test that trainer can train for one epoch."""
        trainer = MercuryTrainer(batch_size=2, log_interval=2)
        trainer.setup_dataset(max_samples=6, max_length=32)  # 3 batches
        trainer.setup_model(d_model=64, num_layers=2, timesteps=10)
        trainer.setup_optimizer()

        # Train for one epoch
        avg_loss = trainer.train_epoch(epoch=1)

        assert isinstance(avg_loss, float)
        assert avg_loss > 0

    def test_trainer_generate_samples(self):
        """Test that trainer can generate samples."""
        trainer = MercuryTrainer()
        trainer.setup_dataset(max_samples=5, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2, timesteps=10)

        # Generate samples
        samples = trainer.generate_samples(num_samples=2, max_length=16)

        assert isinstance(samples, torch.Tensor)
        assert samples.shape[0] == 2  # num_samples
        assert samples.shape[1] <= 16  # max_length

    def test_trainer_full_training_loop(self):
        """Test that trainer can run full training loop."""
        trainer = MercuryTrainer(batch_size=2, num_epochs=2, log_interval=2)
        trainer.setup_dataset(max_samples=4, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2, timesteps=10)
        trainer.setup_optimizer()

        # Run training
        training_losses = trainer.train()

        assert isinstance(training_losses, list)
        assert len(training_losses) == 2  # num_epochs
        assert all(isinstance(loss, float) for loss in training_losses)
        assert all(loss > 0 for loss in training_losses)


class TestTrainingIntegration:
    """Integration tests for the training pipeline."""

    def test_training_with_real_dataset(self):
        """Test training with real CodeDataset."""
        trainer = MercuryTrainer(batch_size=2, num_epochs=1)

        # Use real dataset but small sample
        trainer.setup_dataset(max_samples=8, max_length=32)
        trainer.setup_model(
            d_model=64, num_layers=2, timesteps=10
        )  # Auto-infer vocab size
        trainer.setup_optimizer()

        # Should be able to train
        losses = trainer.train()
        assert len(losses) == 1
        assert losses[0] > 0

    def test_training_saves_best_model(self):
        """Test that training saves the best model."""
        trainer = MercuryTrainer(batch_size=2, num_epochs=2)
        trainer.setup_dataset(max_samples=4, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2, timesteps=10)
        trainer.setup_optimizer()

        # Train with checkpoint saving
        checkpoint_dir = Path("test_checkpoints")
        checkpoint_dir.mkdir(exist_ok=True)

        try:
            trainer.train(save_checkpoints=True, checkpoint_dir=checkpoint_dir)

            # Should have saved at least one checkpoint
            checkpoints = list(checkpoint_dir.glob("*.pt"))
            assert len(checkpoints) > 0

        finally:
            # Clean up
            if checkpoint_dir.exists():
                import shutil

                shutil.rmtree(checkpoint_dir)

    def test_training_with_different_device(self):
        """Test that training works with different device settings."""
        # Test CPU training
        trainer = MercuryTrainer(device="cpu", batch_size=2, num_epochs=1)
        trainer.setup_dataset(max_samples=4, max_length=32)
        trainer.setup_model(d_model=64, num_layers=2, timesteps=10)
        trainer.setup_optimizer()

        losses = trainer.train()
        assert len(losses) == 1

    def test_training_memory_efficiency(self):
        """Test that training is memory efficient."""
        trainer = MercuryTrainer(batch_size=4, num_epochs=1)
        trainer.setup_dataset(max_samples=16, max_length=64)
        trainer.setup_model(d_model=64, num_layers=2, timesteps=10)
        trainer.setup_optimizer()

        # Should be able to train without memory issues
        losses = trainer.train()
        assert len(losses) == 1
        assert losses[0] > 0
