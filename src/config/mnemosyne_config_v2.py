"""
Refactored Titans Configuration with Ray and MLflow Integration

This module provides a cleaner, nested configuration system that integrates
with Ray for distributed training and MLflow for experiment tracking.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional


@dataclass
class ModelConfig:
    """Core model architecture settings."""

    dim: int = 4096
    layers: int = 32
    heads: int = 32
    vocab_size: int = 128256
    window_size: int = 4096
    activation: str = "gelu"
    dropout: float = 0.1


@dataclass
class MemoryConfig:
    """Memory system configuration."""

    dim: int = 2048
    layers: int = 8
    capacity: int = 100_000  # Reduced default for faster experiments

    # Surprise thresholds
    surprise_high: float = 0.8
    surprise_medium: float = 0.5
    surprise_low: float = 0.2

    # Update settings
    update_frequency: int = 100
    learning_rate: float = 0.01
    decay_rate: float = 0.99

    # Integration method
    integration: Literal["MAC", "MAL", "MAG"] = "MAG"


@dataclass
class TrainingConfig:
    """Training configuration compatible with Ray."""

    batch_size: int = 32
    learning_rate: float = 4e-4
    warmup_steps: int = 2000
    gradient_clip: float = 1.0

    # Ray-specific settings
    num_workers: int = 4
    use_gpu: bool = True
    resources_per_worker: Dict = field(
        default_factory=lambda: {"CPU": 4, "GPU": 0.5}  # For multi-GPU training
    )

    # Checkpointing (works with Ray Train)
    checkpoint_frequency: int = 1000
    checkpoint_dir: str = "s3://seaweedfs-s3.seaweedfs.svc.cluster.local:8333/checkpoints"

    # MLflow tracking
    mlflow_tracking_uri: str = "http://<gpu-host>:30500"
    mlflow_experiment_name: str = "titans-diffusion"


@dataclass
class OptimizationConfig:
    """Hyperparameter optimization with Ray Tune and MLflow."""

    # Search space for Ray Tune
    search_space: Dict = field(
        default_factory=lambda: {
            "memory.capacity": [10_000, 100_000, 1_000_000],
            "memory.surprise_high": [0.7, 0.8, 0.9],
            "memory.learning_rate": [0.001, 0.01, 0.1],
            "training.batch_size": [16, 32, 64],
            "training.learning_rate": [1e-4, 4e-4, 1e-3],
        }
    )

    # Ray Tune settings
    num_samples: int = 50  # Number of trials
    max_concurrent_trials: int = 4
    metric: str = "val_perplexity"
    mode: str = "min"

    # Resource allocation per trial
    resources_per_trial: Dict = field(default_factory=lambda: {"cpu": 4, "gpu": 0.5})

    # MLflow integration
    log_to_mlflow: bool = True


@dataclass
class DiffusionConfig:
    """Diffusion process settings."""

    timesteps: int = 1000
    noise_schedule: Literal["cosine", "linear"] = "cosine"
    sampling_method: Literal["tweedie", "ddpm", "ddim"] = "tweedie"
    sampling_steps: int = 50  # Reduced default for speed


@dataclass
class MnemosyneConfig:
    """Main configuration with nested groups."""

    model: ModelConfig = field(default_factory=ModelConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)

    # Environment settings
    device: str = "cuda"
    seed: int = 42

    def to_ray_tune_config(self) -> Dict:
        """Convert to Ray Tune compatible format."""
        return {
            "model_dim": self.model.dim,
            "memory_capacity": self.memory.capacity,
            "batch_size": self.training.batch_size,
            "learning_rate": self.training.learning_rate,
            # Add more as needed
        }

    def to_mlflow_params(self) -> Dict:
        """Flatten config for MLflow logging."""
        params = {}

        # Model params
        for key, value in self.model.__dict__.items():
            params[f"model.{key}"] = value

        # Memory params
        for key, value in self.memory.__dict__.items():
            params[f"memory.{key}"] = value

        # Training params
        for key, value in self.training.__dict__.items():
            if key not in ["resources_per_worker"]:  # Skip complex types
                params[f"training.{key}"] = value

        return params


class MnemosynePresets:
    """Pre-configured settings for common use cases."""

    @staticmethod
    def FAST():
        """Fast configuration for experiments."""
        return MnemosyneConfig(
            model=ModelConfig(dim=1024, layers=12, heads=16),
            memory=MemoryConfig(capacity=10_000, update_frequency=500),
            training=TrainingConfig(batch_size=64, num_workers=2),
            diffusion=DiffusionConfig(sampling_steps=10),
        )

    @staticmethod
    def BALANCED():
        """Balanced configuration for general use."""
        return MnemosyneConfig()  # Uses all defaults

    @staticmethod
    def ACCURATE():
        """High-quality configuration for research."""
        return MnemosyneConfig(
            model=ModelConfig(dim=4096, layers=32),
            memory=MemoryConfig(capacity=2_000_000, update_frequency=50),
            training=TrainingConfig(batch_size=16, gradient_clip=0.5),
            diffusion=DiffusionConfig(sampling_steps=100),
        )

    @staticmethod
    def DISTRIBUTED():
        """Optimized for distributed training on Ray cluster."""
        return MnemosyneConfig(
            training=TrainingConfig(
                num_workers=8,
                resources_per_worker={"CPU": 4, "GPU": 1},
                batch_size=128,  # Larger batch for distributed
            ),
            memory=MemoryConfig(capacity=500_000),  # Medium size for efficiency
        )


# Ray Tune search space builder
def build_ray_tune_search_space(base_config: MnemosyneConfig) -> Dict:
    """Build Ray Tune search space from config."""
    from ray import tune

    search_space = {}
    for param_path, values in base_config.optimization.search_space.items():
        if isinstance(values, list):
            search_space[param_path] = tune.choice(values)
        elif isinstance(values, tuple) and len(values) == 2:
            search_space[param_path] = tune.uniform(values[0], values[1])

    return search_space


# MLflow integration helpers
def setup_mlflow_tracking(config: MnemosyneConfig):
    """Setup MLflow tracking with config."""
    import mlflow

    mlflow.set_tracking_uri(config.training.mlflow_tracking_uri)
    mlflow.set_experiment(config.training.mlflow_experiment_name)

    # Log all parameters
    mlflow.log_params(config.to_mlflow_params())

    return mlflow


# Ray Train integration
def create_ray_trainer(config: MnemosyneConfig):
    """Create Ray Train trainer with proper configuration."""
    from ray import train
    from ray.train import CheckpointConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    scaling_config = ScalingConfig(
        num_workers=config.training.num_workers,
        use_gpu=config.training.use_gpu,
        resources_per_worker=config.training.resources_per_worker,
    )

    checkpoint_config = CheckpointConfig(
        checkpoint_frequency=config.training.checkpoint_frequency,
        checkpoint_at_end=True,
        checkpoint_score_attribute="val_loss",
        checkpoint_score_order="min",
    )

    return TorchTrainer(
        train_loop_per_worker=train_titans_model,  # Your training function
        scaling_config=scaling_config,
        run_config=train.RunConfig(
            checkpoint_config=checkpoint_config,
            storage_path=config.training.checkpoint_dir,
        ),
    )


if __name__ == "__main__":
    # Example usage

    # 1. Quick experiment
    config = MnemosynePresets.FAST()
    print(f"Fast config: {config.memory.capacity} memory slots")

    # 2. Distributed training
    dist_config = MnemosynePresets.DISTRIBUTED()
    trainer = create_ray_trainer(dist_config)

    # 3. Hyperparameter optimization
    from ray import tune

    search_config = MnemosynePresets.BALANCED()
    search_space = build_ray_tune_search_space(search_config)

    analysis = tune.run(
        train_titans_model,
        config=search_space,
        num_samples=search_config.optimization.num_samples,
        resources_per_trial=search_config.optimization.resources_per_trial,
        metric=search_config.optimization.metric,
        mode=search_config.optimization.mode,
    )
