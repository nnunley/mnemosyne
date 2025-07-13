"""
Integration tests for the complete training pipeline.

Tests the end-to-end workflow including:
- Data loading
- Model training
- Checkpointing
- Generation
- Memory integration
"""

import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.train_mnemosyne import train_step
from src.data import DiffusionDataCollator, TextDataset, create_dataloaders
from src.models.mnemosyne_model import MnemosyneConfig, MnemosyneWithDiffusion, get_mnemosyne_small
from src.models.mnemosyne_memory_integrated import IntegratedTitansConfig


class TestTrainingPipeline:
    """Test complete training pipeline."""

    @pytest.fixture
    def training_config(self, temp_checkpoint_dir):
        """Create training configuration."""
        return {
            "model_size": "small",
            "vocab_size": 1000,
            "batch_size": 4,
            "learning_rate": 1e-3,
            "max_length": 128,
            "checkpoint_dir": str(temp_checkpoint_dir),
            "epochs": 2,
            "use_diffusion": True,
        }

    @pytest.fixture
    def temp_checkpoint_dir(self):
        """Create temporary checkpoint directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def sample_data_files(self):
        """Create sample data files for testing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create training data
            train_file = tmpdir / "train.txt"
            with open(train_file, "w") as f:
                f.write("This is training data. " * 500)
                f.write("It contains many sentences for testing. " * 300)

            # Create validation data
            val_file = tmpdir / "val.txt"
            with open(val_file, "w") as f:
                f.write("This is validation data. " * 200)
                f.write("It is different from training data. " * 100)

            yield {"train": [str(train_file)], "val": [str(val_file)]}

    def test_model_initialization(self, training_config):
        """Test model can be initialized with config."""
        config = get_mnemosyne_small()
        config.vocab_size = training_config["vocab_size"]

        model = MnemosyneWithDiffusion(config)

        assert model is not None
        assert model.config.vocab_size == training_config["vocab_size"]

    def test_data_loading(self, sample_data_files, training_config):
        """Test data loading pipeline."""
        dataloaders = create_dataloaders(
            train_paths=sample_data_files["train"],
            val_paths=sample_data_files["val"],
            tokenizer_name="gpt2",
            batch_size=training_config["batch_size"],
            max_length=training_config["max_length"],
            num_workers=0,  # Single process for testing
        )

        assert "train" in dataloaders
        assert "val" in dataloaders

        # Test loading a batch
        train_batch = next(iter(dataloaders["train"]))
        assert "input_ids" in train_batch
        assert "attention_mask" in train_batch
        assert train_batch["input_ids"].shape[0] == training_config["batch_size"]

    def test_single_training_step(self, training_config):
        """Test a single training step."""
        # Create model
        config = get_mnemosyne_small()
        config.vocab_size = training_config["vocab_size"]
        model = MnemosyneWithDiffusion(config)

        # Create optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=training_config["learning_rate"])

        # Create dummy batch
        batch = {
            "input_ids": torch.randint(0, config.vocab_size, (4, 128)),
            "attention_mask": torch.ones(4, 128),
            "labels": torch.randint(0, config.vocab_size, (4, 128)),
        }

        # Run training step
        device = torch.device("cpu")
        metrics = train_step(
            model=model,
            batch=batch,
            optimizer=optimizer,
            device=device,
            use_diffusion=training_config["use_diffusion"],
        )

        assert "loss" in metrics
        assert metrics["loss"] > 0
        assert not torch.isnan(torch.tensor(metrics["loss"]))

    def test_training_with_memory(self, training_config):
        """Test training with memory enabled."""
        # Create model with memory
        config = get_mnemosyne_small()
        config.vocab_size = training_config["vocab_size"]
        config.use_memory = True
        config.memory_layers = [1]  # Add memory to layer 1

        # Note: This would require updating MnemosyneModel to actually use memory
        # For now, just test configuration
        model = MnemosyneWithDiffusion(config)

        assert model.config.use_memory is True
        assert model.config.memory_config is not None

    @pytest.mark.slow
    def test_multi_epoch_training(self, training_config, sample_data_files, temp_checkpoint_dir):
        """Test training for multiple epochs."""
        # Create model
        config = get_mnemosyne_small()
        config.vocab_size = 50257  # GPT-2 vocab for real tokenizer
        model = MnemosyneWithDiffusion(config)

        # Create data loaders
        dataloaders = create_dataloaders(
            train_paths=sample_data_files["train"],
            val_paths=sample_data_files["val"],
            tokenizer_name="gpt2",
            batch_size=training_config["batch_size"],
            max_length=training_config["max_length"],
            num_workers=0,
        )

        # Create optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=training_config["learning_rate"])

        device = torch.device("cpu")
        model = model.to(device)

        # Training loop
        train_losses = []
        val_losses = []

        for epoch in range(training_config["epochs"]):
            # Training
            model.train()
            epoch_train_losses = []

            for i, batch in enumerate(dataloaders["train"]):
                if i >= 5:  # Limit batches for testing
                    break

                metrics = train_step(
                    model=model,
                    batch=batch,
                    optimizer=optimizer,
                    device=device,
                    use_diffusion=training_config["use_diffusion"],
                )
                epoch_train_losses.append(metrics["loss"])

            avg_train_loss = sum(epoch_train_losses) / len(epoch_train_losses)
            train_losses.append(avg_train_loss)

            # Validation
            model.eval()
            epoch_val_losses = []

            with torch.no_grad():
                for i, batch in enumerate(dataloaders["val"]):
                    if i >= 3:  # Limit batches
                        break

                    input_ids = batch["input_ids"].to(device)
                    labels = batch.get("labels", input_ids).to(device)

                    if training_config["use_diffusion"]:
                        timesteps = torch.randint(
                            0,
                            model.config.diffusion_config.max_timesteps,
                            (input_ids.shape[0],),
                            device=device,
                        )
                        x_t = model.diffusion.q_sample(input_ids, timesteps)
                        outputs = model(x_t, timesteps=timesteps, labels=labels)
                    else:
                        outputs = model(input_ids, labels=labels)

                    epoch_val_losses.append(outputs["loss"].item())

            if epoch_val_losses:
                avg_val_loss = sum(epoch_val_losses) / len(epoch_val_losses)
                val_losses.append(avg_val_loss)

        # Check that training happened
        assert len(train_losses) == training_config["epochs"]
        assert all(loss > 0 for loss in train_losses)

        # Save checkpoint
        checkpoint_path = temp_checkpoint_dir / "test_checkpoint.pt"
        torch.save(
            {
                "epoch": training_config["epochs"],
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": model.config,
                "train_losses": train_losses,
                "val_losses": val_losses,
            },
            checkpoint_path,
        )

        assert checkpoint_path.exists()

    def test_checkpoint_loading(self, temp_checkpoint_dir):
        """Test loading model from checkpoint."""
        # Create and save a model
        config = get_mnemosyne_small()
        config.vocab_size = 1000
        model = MnemosyneWithDiffusion(config)

        checkpoint_path = temp_checkpoint_dir / "test_checkpoint.pt"
        torch.save({"model_state_dict": model.state_dict(), "config": config}, checkpoint_path)

        # Load model
        checkpoint = torch.load(checkpoint_path)
        loaded_config = checkpoint["config"]
        loaded_model = MnemosyneWithDiffusion(loaded_config)
        loaded_model.load_state_dict(checkpoint["model_state_dict"])

        # Check parameters match
        for (name1, param1), (name2, param2) in zip(
            model.named_parameters(), loaded_model.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1, param2)

    def test_generation_after_training(self, temp_checkpoint_dir):
        """Test generation with trained model."""
        # Create a small trained model
        config = get_mnemosyne_small()
        config.vocab_size = 1000
        model = MnemosyneWithDiffusion(config)

        # Simulate some training (just to have non-random weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(5):
            batch = {
                "input_ids": torch.randint(0, 1000, (2, 64)),
                "labels": torch.randint(0, 1000, (2, 64)),
            }
            outputs = model(**batch)
            loss = outputs["loss"]
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # Test autoregressive generation
        model.eval()
        with torch.no_grad():
            prompt = torch.randint(0, 1000, (1, 10))
            generated = model.model.generate(
                input_ids=prompt, max_length=30, temperature=1.0, do_sample=True
            )

        assert generated.shape[1] == 30
        assert generated[:, :10].equal(prompt)  # Prompt preserved

        # Test diffusion sampling
        with torch.no_grad():
            samples = model.sample(num_samples=2, seq_length=32, temperature=1.0)

        assert samples.shape == (2, 32)
        assert (samples >= 0).all()
        assert (samples < 1000).all()


class TestMemoryIntegration:
    """Test memory integration in training pipeline."""

    def test_memory_config_creation(self):
        """Test creating configuration with memory."""
        config = MnemosyneConfig(
            vocab_size=1000,
            d_model=256,
            n_heads=8,
            n_layers=4,
            use_memory=True,
            memory_layers=[1, 3],
        )

        assert config.use_memory is True
        assert config.memory_config is not None
        assert config.memory_config.memory_dim == 256
        assert config.memory_layers == [1, 3]

    def test_memory_config_yaml(self, temp_checkpoint_dir):
        """Test loading memory config from YAML."""
        config_dict = {
            "model_size": "custom",
            "vocab_size": 1000,
            "d_model": 256,
            "n_heads": 8,
            "n_layers": 4,
            "use_memory": True,
            "memory_config": {
                "memory_capacity": 10000,
                "enable_test_time_learning": True,
                "use_rl_controller": True,
            },
            "memory_layers": [1, 2, 3],
        }

        config_path = temp_checkpoint_dir / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_dict, f)

        # Load config
        with open(config_path, "r") as f:
            loaded_config = yaml.safe_load(f)

        assert loaded_config["use_memory"] is True
        assert loaded_config["memory_config"]["use_rl_controller"] is True

    @pytest.mark.slow
    def test_training_with_test_time_adaptation(self):
        """Test that test-time learning works during evaluation."""
        # Create model with memory and test-time learning
        config = MnemosyneConfig(
            vocab_size=1000,
            d_model=128,
            n_heads=4,
            n_layers=2,
            use_memory=True,
            memory_config=IntegratedTitansConfig(
                memory_capacity=100,
                memory_dim=128,
                enable_test_time_learning=True,
                test_time_lr=0.01,
            ),
            memory_layers=[1],
        )

        # This would require full memory integration in MnemosyneModel
        # For now, just test the configuration
        assert config.memory_config.enable_test_time_learning is True
        assert config.memory_config.test_time_lr == 0.01


class TestDistributedTraining:
    """Test distributed training setup."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires GPU")
    def test_multi_gpu_model(self):
        """Test model can be distributed across GPUs."""
        config = get_mnemosyne_small()
        model = MnemosyneWithDiffusion(config)

        # Test DataParallel
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
            model = model.cuda()

            # Test forward pass
            batch = torch.randint(0, config.vocab_size, (8, 128)).cuda()
            outputs = model(batch)

            assert outputs["logits"].shape[0] == 8

    def test_gradient_accumulation(self):
        """Test gradient accumulation for large effective batch sizes."""
        config = get_mnemosyne_small()
        config.vocab_size = 1000
        model = MnemosyneWithDiffusion(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        accumulation_steps = 4
        total_loss = 0

        # Accumulate gradients
        for step in range(accumulation_steps):
            batch = {
                "input_ids": torch.randint(0, 1000, (2, 64)),
                "labels": torch.randint(0, 1000, (2, 64)),
            }

            outputs = model(**batch)
            loss = outputs["loss"] / accumulation_steps
            loss.backward()
            total_loss += loss.item()

        # Update weights
        optimizer.step()
        optimizer.zero_grad()

        assert total_loss > 0


class TestEndToEndScenarios:
    """Test realistic end-to-end scenarios."""

    @pytest.mark.slow
    def test_fine_tuning_scenario(self, sample_data_files, temp_checkpoint_dir):
        """Test fine-tuning a pretrained model."""
        # Create and "pretrain" a model
        config = get_mnemosyne_small()
        config.vocab_size = 50257
        model = MnemosyneWithDiffusion(config)

        # Simulate pretraining
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for _ in range(10):
            batch = {
                "input_ids": torch.randint(0, 50257, (4, 128)),
                "labels": torch.randint(0, 50257, (4, 128)),
            }
            outputs = model(**batch)
            outputs["loss"].backward()
            optimizer.step()
            optimizer.zero_grad()

        # Save "pretrained" checkpoint
        pretrained_path = temp_checkpoint_dir / "pretrained.pt"
        torch.save({"model_state_dict": model.state_dict(), "config": config}, pretrained_path)

        # Load for fine-tuning
        checkpoint = torch.load(pretrained_path)
        model = MnemosyneWithDiffusion(checkpoint["config"])
        model.load_state_dict(checkpoint["model_state_dict"])

        # Fine-tune with smaller learning rate
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        # Create fine-tuning data loader
        dataloaders = create_dataloaders(
            train_paths=sample_data_files["train"],
            tokenizer_name="gpt2",
            batch_size=2,
            max_length=128,
            num_workers=0,
        )

        # Fine-tune for a few steps
        model.train()
        for i, batch in enumerate(dataloaders["train"]):
            if i >= 5:
                break

            metrics = train_step(
                model=model,
                batch=batch,
                optimizer=optimizer,
                device=torch.device("cpu"),
                use_diffusion=False,  # Standard LM fine-tuning
            )

        # Model should still work
        model.eval()
        with torch.no_grad():
            test_input = torch.randint(0, 50257, (1, 10))
            generated = model.model.generate(test_input, max_length=20)
            assert generated.shape[1] == 20

    def test_model_export(self, temp_checkpoint_dir):
        """Test exporting model for deployment."""
        config = get_mnemosyne_small()
        config.vocab_size = 1000
        model = MnemosyneWithDiffusion(config)

        # Export just the core model (without diffusion wrapper)
        core_model = model.model
        core_model.eval()

        # Save in different formats
        # 1. State dict
        torch.save(core_model.state_dict(), temp_checkpoint_dir / "model_weights.pt")

        # 2. Full model
        torch.save(core_model, temp_checkpoint_dir / "model_full.pt")

        # 3. TorchScript (if supported)
        try:
            example_input = torch.randint(0, 1000, (1, 32))
            traced_model = torch.jit.trace(core_model, (example_input,))
            traced_model.save(str(temp_checkpoint_dir / "model_traced.pt"))
        except Exception:
            # TorchScript might not work with all model features
            pass

        # Check files exist
        assert (temp_checkpoint_dir / "model_weights.pt").exists()
        assert (temp_checkpoint_dir / "model_full.pt").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
