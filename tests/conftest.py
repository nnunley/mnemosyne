"""
Shared test fixtures and utilities to eliminate code duplication.
"""

import pytest
import torch
from pathlib import Path

from src.config import ModelConfig, TrainingConfig, DatasetConfig
from src.models.mercury import MercuryModel
from src.models.transformer import MercuryTransformer
from src.models.diffusion import NoiseSchedule
from src.training.dataset import CodeDataset
from src.training.trainer import MercuryTrainer


# Configuration fixtures
@pytest.fixture
def model_config():
    """Standard model configuration for testing."""
    return ModelConfig().small_config()


@pytest.fixture
def training_config():
    """Standard training configuration for testing."""
    config = TrainingConfig()
    config.batch_size = 2
    config.num_epochs = 1
    config.log_interval = 1
    return config


@pytest.fixture
def dataset_config():
    """Standard dataset configuration for testing."""
    return DatasetConfig().test_config()


# Model fixtures
@pytest.fixture
def noise_schedule(model_config):
    """NoiseSchedule instance for testing."""
    return NoiseSchedule(
        timesteps=model_config.timesteps,
        schedule_type=model_config.schedule_type,
        beta_start=model_config.beta_start,
        beta_end=model_config.beta_end,
    )


@pytest.fixture
def transformer(model_config):
    """MercuryTransformer instance for testing."""
    return MercuryTransformer(
        vocab_size=model_config.vocab_size,
        d_model=model_config.d_model,
        num_layers=model_config.num_layers,
        num_heads=model_config.num_heads,
        max_seq_len=model_config.max_seq_len,
        dropout=model_config.dropout,
    )


@pytest.fixture
def mercury_model(model_config):
    """MercuryModel instance for testing."""
    return MercuryModel(
        vocab_size=model_config.vocab_size,
        d_model=model_config.d_model,
        num_layers=model_config.num_layers,
        num_heads=model_config.num_heads,
        max_seq_len=model_config.max_seq_len,
        dropout=model_config.dropout,
        timesteps=model_config.timesteps,
        schedule_type=model_config.schedule_type,
        beta_start=model_config.beta_start,
        beta_end=model_config.beta_end,
    )


@pytest.fixture
def sample_dataset(dataset_config):
    """CodeDataset instance for testing."""
    return CodeDataset(
        dataset_name=dataset_config.dataset_name,
        language=dataset_config.language,
        split=dataset_config.split,
        max_length=dataset_config.max_length,
        max_samples=dataset_config.max_samples,
        tokenizer_name=dataset_config.tokenizer_name,
    )


@pytest.fixture
def trainer(training_config):
    """MercuryTrainer instance for testing."""
    return MercuryTrainer(
        learning_rate=training_config.learning_rate,
        batch_size=training_config.batch_size,
        num_epochs=training_config.num_epochs,
        device=training_config.device,
        log_interval=training_config.log_interval,
    )


# Tensor fixtures
@pytest.fixture
def sample_tokens(model_config):
    """Sample token tensor for testing."""
    batch_size = 2
    seq_len = 32
    return torch.randint(0, model_config.vocab_size, (batch_size, seq_len))


@pytest.fixture
def sample_timesteps(model_config):
    """Sample timestep tensor for testing."""
    batch_size = 2
    return torch.randint(0, model_config.timesteps, (batch_size,))


# Cleanup fixture
@pytest.fixture
def temp_checkpoint_dir():
    """Temporary directory for checkpoint testing."""
    checkpoint_dir = Path("test_checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    yield checkpoint_dir

    # Cleanup
    if checkpoint_dir.exists():
        import shutil

        shutil.rmtree(checkpoint_dir)


# Assertion utilities
class TensorAssertions:
    """Utility class for common tensor assertions."""

    @staticmethod
    def assert_tensor_shape(tensor: torch.Tensor, expected_shape: tuple):
        """Assert tensor has expected shape."""
        assert (
            tensor.shape == expected_shape
        ), f"Expected shape {expected_shape}, got {tensor.shape}"

    @staticmethod
    def assert_valid_loss(loss: torch.Tensor):
        """Assert loss tensor is valid."""
        assert isinstance(
            loss, torch.Tensor
        ), f"Expected torch.Tensor, got {type(loss)}"
        assert loss.dim() == 0, f"Loss should be scalar, got shape {loss.shape}"
        assert loss.item() > 0, f"Loss should be positive, got {loss.item()}"
        assert torch.isfinite(loss), "Loss should be finite"

    @staticmethod
    def assert_valid_tokens(tokens: torch.Tensor, vocab_size: int):
        """Assert token tensor is valid."""
        assert isinstance(
            tokens, torch.Tensor
        ), f"Expected torch.Tensor, got {type(tokens)}"
        assert tokens.dtype == torch.long, f"Expected dtype long, got {tokens.dtype}"
        assert torch.all(tokens >= 0), "All token IDs should be non-negative"
        assert torch.all(tokens < vocab_size), f"All token IDs should be < {vocab_size}"

    @staticmethod
    def assert_valid_probabilities(probs: torch.Tensor):
        """Assert probability tensor is valid."""
        assert isinstance(
            probs, torch.Tensor
        ), f"Expected torch.Tensor, got {type(probs)}"
        assert torch.all(probs >= 0), "All probabilities should be non-negative"
        assert torch.all(probs <= 1), "All probabilities should be <= 1"
        assert torch.allclose(
            probs.sum(dim=-1), torch.ones(probs.shape[:-1])
        ), "Probabilities should sum to 1"


@pytest.fixture
def assert_tensor():
    """Fixture providing tensor assertion utilities."""
    return TensorAssertions()


# Model validation utilities
class ModelValidators:
    """Utility class for model validation."""

    @staticmethod
    def validate_model_setup(model, expected_vocab_size=None, expected_d_model=None):
        """Validate basic model setup."""
        assert model is not None, "Model should not be None"
        assert hasattr(model, "forward"), "Model should have forward method"

        if expected_vocab_size:
            # Check if model has vocab_size attribute or can infer it
            if hasattr(model, "vocab_size"):
                assert model.vocab_size == expected_vocab_size

        if expected_d_model:
            if hasattr(model, "d_model"):
                assert model.d_model == expected_d_model

    @staticmethod
    def validate_trainer_setup(
        trainer, has_model=False, has_dataset=False, has_optimizer=False
    ):
        """Validate trainer setup state."""
        if has_model:
            assert trainer.model is not None, "Trainer should have model"

        if has_dataset:
            assert trainer.dataset is not None, "Trainer should have dataset"
            assert (
                trainer.train_dataloader is not None
            ), "Trainer should have dataloader"

        if has_optimizer:
            assert trainer.optimizer is not None, "Trainer should have optimizer"


@pytest.fixture
def validate_model():
    """Fixture providing model validation utilities."""
    return ModelValidators()


# Common test data
@pytest.fixture
def sample_code_snippets():
    """Sample code snippets for testing."""
    return [
        "def hello_world():\n    print('Hello, World!')",
        "def add_numbers(a, b):\n    return a + b",
        "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n-1)",
    ]
