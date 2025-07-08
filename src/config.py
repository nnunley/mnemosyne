"""
Configuration classes for Mercury diffusion model.
Eliminates parameter duplication across components.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for Mercury model components."""

    # Core model parameters
    vocab_size: int = 50257  # GPT-2 tokenizer size
    d_model: int = 512  # Model dimension (hidden size)
    num_layers: int = 6
    num_heads: int = 8
    max_seq_len: int = 1024
    dropout: float = 0.1  # Dropout probability

    # Diffusion parameters
    timesteps: int = 1000
    schedule_type: str = "cosine"
    beta_start: float = 1e-4
    beta_end: float = 0.02

    def small_config(self) -> "ModelConfig":
        """Return a small configuration for testing/debugging."""
        return ModelConfig(
            vocab_size=self.vocab_size,
            d_model=64,
            num_layers=2,
            num_heads=4,
            max_seq_len=128,
            timesteps=10,
        )

    def validate(self):
        """Validate configuration parameters."""
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )

        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")

        if self.timesteps <= 0:
            raise ValueError(f"timesteps must be positive, got {self.timesteps}")

        if self.schedule_type not in ["linear", "cosine"]:
            raise ValueError(
                f"schedule_type must be 'linear' or 'cosine', got {self.schedule_type}"
            )


@dataclass
class TrainingConfig:
    """Configuration for training parameters."""

    # Training hyperparameters
    learning_rate: float = 1e-4
    batch_size: int = 8
    num_epochs: int = 10
    log_interval: int = 100
    device: str = "cpu"

    # Dataset parameters
    dataset_name: str = "code-search-net/code_search_net"
    language: str = "python"
    split: str = "train"
    max_length: int = 512
    max_samples: Optional[int] = None

    # Checkpointing
    save_interval: int = 1
    checkpoint_dir: str = "checkpoints"

    # Gradient clipping
    gradient_clip_norm: Optional[float] = 1.0  # None to disable clipping

    def validate(self):
        """Validate training configuration."""
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")

        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")

        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}")


@dataclass
class DatasetConfig:
    """Configuration for dataset parameters."""

    dataset_name: str = "code-search-net/code_search_net"
    language: str = "python"
    split: str = "train"
    max_length: int = 512
    max_samples: Optional[int] = None
    tokenizer_name: str = "gpt2"

    def test_config(self) -> "DatasetConfig":
        """Return a small configuration for testing."""
        return DatasetConfig(
            dataset_name=self.dataset_name,
            language=self.language,
            split=self.split,
            max_length=64,
            max_samples=10,
            tokenizer_name=self.tokenizer_name,
        )
