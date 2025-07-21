"""
Pydantic configuration models for SEDD training.

Provides type-safe configuration handling with validation and serialization.
"""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ExperimentConfig(BaseModel):
    """Experiment configuration."""

    name: str = Field(..., description="Experiment name")
    version: str = Field("1.0", description="Experiment version")
    description: Optional[str] = Field(None, description="Experiment description")
    tags: List[str] = Field(default_factory=list, description="Experiment tags")


class ModelConfig(BaseModel):
    """Model architecture configuration."""

    type: str = Field("sedd_enhanced", description="Model type")
    vocab_size: int = Field(50257, description="Vocabulary size", ge=1)
    max_position_embeddings: int = Field(512, description="Maximum sequence length", ge=1)
    hidden_size: int = Field(768, description="Hidden dimension size", ge=1)
    num_layers: int = Field(12, description="Number of transformer layers", ge=1)
    num_heads: int = Field(12, description="Number of attention heads", ge=1)
    intermediate_size: int = Field(3072, description="FFN intermediate size", ge=1)
    dropout: float = Field(0.1, description="Dropout probability", ge=0.0, le=1.0)

    @field_validator("num_heads")
    @classmethod
    def heads_divide_hidden(cls, v, info):
        """Validate that hidden_size is divisible by num_heads.

        Args:
            v: Number of attention heads
            info: Pydantic validation info containing field data

        Returns:
            Validated num_heads value

        Raises:
            ValueError: If hidden_size is not divisible by num_heads
        """
        if info.data.get("hidden_size") and info.data["hidden_size"] % v != 0:
            raise ValueError(
                f"hidden_size ({info.data['hidden_size']}) must be divisible by num_heads ({v})"
            )
        return v


class DiffusionConfig(BaseModel):
    """Diffusion process configuration."""

    timesteps: int = Field(1000, description="Number of diffusion timesteps", ge=1)
    schedule_type: Literal["linear", "cosine", "exponential", "adaptive"] = Field(
        "cosine", description="Noise schedule type"
    )
    parameterization: Literal["x0", "eps", "v"] = Field(
        "x0", description="Diffusion parameterization"
    )


class ScoreNetworkConfig(BaseModel):
    """Score network configuration."""

    time_embed_dim: int = Field(128, description="Time embedding dimension", ge=1)
    use_positional_encoding: bool = Field(True, description="Use positional encoding")


class EnhancedFeaturesConfig(BaseModel):
    """Enhanced SEDD features configuration."""

    use_log_space: bool = Field(True, description="Use log-space computations")
    temperature: float = Field(1.0, description="Temperature for sampling", gt=0.0)
    weight_scheme: Literal[
        "uniform", "degree", "frequency", "entropy", "adaptive", "learned"
    ] = Field("uniform", description="Weighting scheme")


class SamplingConfig(BaseModel):
    """Sampling configuration."""

    method: Literal["euler", "tweedie", "ddim"] = Field("tweedie", description="Sampling method")
    tau_leaping: bool = Field(True, description="Use tau-leaping optimization")
    predictor_steps: int = Field(50, description="Number of predictor steps", ge=1)
    schedule: Literal["linear", "cosine", "exponential", "adaptive"] = Field(
        "adaptive", description="Sampling schedule"
    )


class SyntaxMaskingConfig(BaseModel):
    """Syntax-aware masking configuration."""

    enabled: bool = Field(True, description="Enable syntax-aware masking")
    mask_probability: float = Field(0.15, description="Token masking probability", ge=0.0, le=1.0)
    preserve_keywords: bool = Field(True, description="Preserve programming language keywords")
    mask_strategy: Literal["random", "syntax_aware", "semantic"] = Field(
        "syntax_aware", description="Masking strategy"
    )


class SEDDConfig(BaseModel):
    """SEDD-specific configuration."""

    score_network: ScoreNetworkConfig = Field(
        default_factory=ScoreNetworkConfig, description="Score network configuration"
    )
    enhanced_features: EnhancedFeaturesConfig = Field(
        default_factory=EnhancedFeaturesConfig, description="Enhanced features configuration"
    )
    sampling: SamplingConfig = Field(
        default_factory=SamplingConfig, description="Sampling configuration"
    )


class DatasetConfig(BaseModel):
    """Dataset configuration."""

    name: str = Field("exercism", description="Dataset name")
    type: str = Field("exercism", description="Dataset type")
    programming_languages: List[str] = Field(
        default_factory=lambda: ["python", "javascript", "rust", "go", "java"],
        description="Programming languages to include",
    )
    natural_languages: List[str] = Field(
        default_factory=lambda: ["en"], description="Natural languages (ISO 639-1 codes)"
    )
    paradigms: Optional[List[str]] = Field(None, description="Programming paradigms")
    max_length: int = Field(512, description="Maximum sequence length", ge=1)
    min_length: int = Field(10, description="Minimum sequence length", ge=1)
    tokenizer: str = Field("gpt2", description="Tokenizer name")
    cache_dir: Path = Field(Path("./data/exercism_cache"), description="Cache directory")
    num_workers: int = Field(4, description="Number of data loading workers", ge=0)

    @field_validator("cache_dir", mode="before")
    @classmethod
    def convert_cache_dir(cls, v):
        """Convert cache directory to Path object if it's a string.

        Args:
            v: Cache directory path as string or Path

        Returns:
            Path object
        """
        return Path(v) if isinstance(v, str) else v

    @field_validator("max_length")
    @classmethod
    def max_length_valid(cls, v, info):
        """Validate that max_length is greater than or equal to min_length.

        Args:
            v: Maximum sequence length
            info: Pydantic validation info containing field data

        Returns:
            Validated max_length value

        Raises:
            ValueError: If max_length < min_length
        """
        if info.data.get("min_length") and v < info.data["min_length"]:
            raise ValueError(f"max_length ({v}) must be >= min_length ({info.data['min_length']})")
        return v


class TrainingConfig(BaseModel):
    """Training configuration."""

    batch_size: int = Field(32, description="Batch size per device", ge=1)
    learning_rate: float = Field(3e-4, description="Initial learning rate", gt=0.0)
    max_steps: int = Field(100000, description="Maximum training steps", ge=1)
    warmup_steps: int = Field(1000, description="Number of warmup steps", ge=0)
    gradient_accumulation_steps: int = Field(1, description="Gradient accumulation steps", ge=1)
    log_every: int = Field(100, description="Logging frequency", ge=1)
    save_every: int = Field(5000, description="Checkpoint save frequency", ge=1)
    eval_every: int = Field(1000, description="Evaluation frequency", ge=1)
    grad_clip: float = Field(1.0, description="Gradient clipping norm", gt=0.0)
    schedule: Literal["linear", "cosine", "constant"] = Field(
        "cosine", description="Learning rate schedule"
    )
    lr_min: float = Field(1e-5, description="Minimum learning rate", gt=0.0)
    weight_decay: float = Field(0.01, description="Weight decay", ge=0.0)

    @field_validator("lr_min")
    @classmethod
    def lr_min_valid(cls, v, info):
        if info.data.get("learning_rate") and v > info.data["learning_rate"]:
            raise ValueError(
                f"lr_min ({v}) must be <= learning_rate ({info.data['learning_rate']})"
            )
        return v


class DistributedConfig(BaseModel):
    """Distributed training configuration."""

    enabled: bool = Field(True, description="Enable distributed training")
    num_workers: int = Field(2, description="Number of workers", ge=1)
    use_gpu: bool = Field(True, description="Use GPU for training")
    force_cpu: bool = Field(False, description="Force CPU usage even if GPU available")
    resources_per_worker: Dict[str, int] = Field(
        default_factory=lambda: {"CPU": 4, "GPU": 1}, description="Resources per worker"
    )


class RayConfig(BaseModel):
    """Ray cluster configuration."""

    address: str = Field(
        "ray://sedd-ray-head-service.ray-cluster.svc.cluster.local:10001",
        description="Ray cluster address",
    )
    dashboard_url: Optional[str] = Field(
        "http://<gpu-host>:31265", description="Ray dashboard URL"
    )


class MLFlowConfig(BaseModel):
    """MLflow configuration."""

    tracking_uri: str = Field(
        "http://<gpu-host>:30500", description="MLflow tracking server URI"
    )
    experiment_name: str = Field("sedd_enhanced_7hr", description="MLflow experiment name")
    run_name: Optional[str] = Field(None, description="MLflow run name")
    tags: Dict[str, str] = Field(default_factory=dict, description="MLflow tags")


class WandbConfig(BaseModel):
    """Weights & Biases configuration."""

    enabled: bool = Field(False, description="Enable W&B logging")
    project: str = Field("sedd-training", description="W&B project name")
    entity: Optional[str] = Field(None, description="W&B entity")
    tags: List[str] = Field(default_factory=list, description="W&B tags")


class LoggingConfig(BaseModel):
    """Logging configuration."""

    mlflow: MLFlowConfig = Field(default_factory=MLFlowConfig, description="MLflow configuration")
    wandb: WandbConfig = Field(default_factory=WandbConfig, description="W&B configuration")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        "INFO", description="Logging level"
    )


class CheckpointConfig(BaseModel):
    """Checkpointing configuration."""

    save_dir: Path = Field(
        Path("./checkpoints/sedd_enhanced"), description="Checkpoint save directory"
    )
    keep_last_n: int = Field(5, description="Number of checkpoints to keep", ge=1)
    resume_from: Optional[Path] = Field(None, description="Resume from checkpoint")

    @field_validator("save_dir", "resume_from", mode="before")
    @classmethod
    def convert_paths(cls, v):
        return Path(v) if v and isinstance(v, str) else v


class DataSourceConfig(BaseModel):
    """Configuration for a single data source in a training stage."""

    name: str = Field(..., description="Dataset name or path")
    weight: float = Field(..., description="Weight in the data mixture", ge=0.0, le=1.0)
    type: str = Field(..., description="Data type (web, code, math, reasoning, etc.)")


class StageHyperparameters(BaseModel):
    """Hyperparameters for a training stage."""

    batch_size: int = Field(8, description="Batch size for this stage", ge=1)
    learning_rate: float = Field(5e-4, description="Learning rate for this stage", gt=0.0)
    max_steps: int = Field(10000, description="Maximum training steps", ge=1)
    gradient_accumulation_steps: int = Field(4, description="Gradient accumulation steps", ge=1)
    context_length: int = Field(2048, description="Context length for this stage", ge=1)


class StageOptimizations(BaseModel):
    """Optimizations for a training stage."""

    use_gqa: bool = Field(True, description="Use Grouped Query Attention")
    gradient_checkpointing: bool = Field(True, description="Use gradient checkpointing")


class TrainingStageConfig(BaseModel):
    """Configuration for a single training stage."""

    name: str = Field(..., description="Stage name")
    description: str = Field(..., description="Stage description")
    duration_tokens: Optional[int] = Field(None, description="Number of tokens to train on")
    data_sources: List[DataSourceConfig] = Field(default_factory=list, description="Data sources")
    hyperparameters: StageHyperparameters = Field(default_factory=StageHyperparameters)
    optimizations: StageOptimizations = Field(default_factory=StageOptimizations)
    special_features: List[str] = Field(
        default_factory=list, description="Special features for this stage"
    )


class MergePeriodConfig(BaseModel):
    """Configuration for a constant learning rate period."""

    start_step: int = Field(..., description="Start step for constant LR period", ge=0)
    end_step: int = Field(..., description="End step for constant LR period", ge=0)
    lr: float = Field(..., description="Learning rate for this period", gt=0.0)


class MergeScheduleConfig(BaseModel):
    """Configuration for checkpoint merging schedule."""

    merge_at_step: int = Field(..., description="Step to perform merge", ge=0)
    merge_weights: List[float] = Field(..., description="Weights for merging checkpoints")


class ModelMergingConfig(BaseModel):
    """Configuration for ByteDance-style model merging."""

    enabled: bool = Field(True, description="Enable model merging")
    strategy: str = Field("bytedance_pma", description="Merging strategy")
    constant_lr_periods: List[MergePeriodConfig] = Field(default_factory=list)
    merge_schedule: List[MergeScheduleConfig] = Field(default_factory=list)
    ema_decay: float = Field(0.9999, description="EMA decay for stability", ge=0.0, le=1.0)
    recovery: Dict[str, Any] = Field(default_factory=dict, description="Recovery configuration")


class TrainingConfigComplete(BaseModel):
    """Complete training configuration."""

    experiment: ExperimentConfig
    model: ModelConfig
    diffusion: DiffusionConfig
    sedd: SEDDConfig
    dataset: DatasetConfig
    training: TrainingConfig
    distributed: DistributedConfig
    ray: RayConfig
    logging: LoggingConfig
    checkpoint: CheckpointConfig

    # Optional multi-stage training configuration
    training_stages: Optional[Dict[str, TrainingStageConfig]] = Field(
        None, description="Multi-stage training configuration"
    )
    model_merging: Optional[ModelMergingConfig] = Field(
        None, description="Model merging configuration"
    )

    # Allow extra fields for flexibility
    model_config = {"extra": "allow"}

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainingConfigComplete":
        """Load configuration from YAML file."""
        from ..utils import ConfigLoader

        data = ConfigLoader.load_config(path)
        return cls(**data)

    def to_yaml(self, path: Path) -> None:
        """Save configuration to YAML file."""
        from ..utils import ConfigLoader

        ConfigLoader.save_config(self.dict(), path, format="yaml")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with proper type conversion."""

        def convert_paths(obj):
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, dict):
                return {k: convert_paths(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_paths(item) for item in obj]
            return obj

        return convert_paths(self.dict())

    @model_validator(mode="after")
    def validate_config(self):
        """Perform cross-field validation."""
        # Ensure batch size is appropriate for distributed training
        if self.distributed and self.training:
            if (
                self.distributed.enabled
                and self.training.batch_size * self.distributed.num_workers > 256
            ):
                import warnings

                warnings.warn(
                    f"Large effective batch size: {self.training.batch_size} * {self.distributed.num_workers} = "
                    f"{self.training.batch_size * self.distributed.num_workers}. Consider reducing batch_size."
                )

        return self


def validate_and_load_config(config_path: Path) -> TrainingConfigComplete:
    """
    Load and validate configuration from YAML file.

    Args:
        config_path: Path to configuration YAML file

    Returns:
        Validated configuration object

    Raises:
        ValidationError: If configuration is invalid
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    return TrainingConfigComplete.from_yaml(config_path)
