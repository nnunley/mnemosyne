"""Simplified configuration system with maximum 3 levels of nesting.

This module provides a cleaner configuration structure that reduces
complexity while maintaining flexibility through presets.
"""

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Simplified model configuration."""

    # Basic settings
    type: Literal["sedd", "mercury", "mnemosyne", "llada"] = "sedd"
    size: Literal["small", "medium", "large", "custom"] = "medium"
    vocab_size: int = 50257

    # Custom settings (only used when size='custom')
    num_layers: Optional[int] = None
    embed_dim: Optional[int] = None
    num_heads: Optional[int] = None

    # Model-specific settings (flat structure)
    use_memory: bool = False  # For mnemosyne
    use_flash_attention: bool = True
    use_rotary: bool = True
    dropout: float = 0.1

    def __init__(self, **data):
        """Initialize model configuration with size-based presets.

        Args:
            **data: Configuration data. If size is not 'custom', applies preset values.
        """
        # Set parameters based on size preset
        if data.get("size") != "custom":
            size = data.get("size", "medium")
            presets = {
                "small": {"num_layers": 6, "embed_dim": 384, "num_heads": 6},
                "medium": {"num_layers": 12, "embed_dim": 768, "num_heads": 12},
                "large": {"num_layers": 24, "embed_dim": 1024, "num_heads": 16},
            }
            if size in presets:
                for key, value in presets[size].items():
                    if data.get(key) is None:
                        data[key] = value
        super().__init__(**data)


class TrainingConfig(BaseModel):
    """Simplified training configuration."""

    # Basic settings
    profile: Literal["fast", "balanced", "quality", "custom"] = "balanced"
    max_steps: int = 100000
    val_interval: int = 1000

    # Custom settings (only used when profile='custom')
    batch_size: Optional[int] = None
    learning_rate: Optional[float] = None
    warmup_steps: Optional[int] = None
    gradient_clip: Optional[float] = None

    # Training options
    mixed_precision: bool = True
    gradient_accumulation: int = 1
    num_workers: int = 4

    def __init__(self, **data):
        """Initialize training configuration with profile-based presets.

        Args:
            **data: Configuration data. If profile is not 'custom', applies preset values.
        """
        # Set parameters based on profile preset
        if data.get("profile") != "custom":
            profile = data.get("profile", "balanced")
            presets = {
                "fast": {
                    "batch_size": 128,
                    "learning_rate": 3e-3,
                    "warmup_steps": 100,
                    "gradient_clip": 1.0,
                },
                "balanced": {
                    "batch_size": 64,
                    "learning_rate": 1e-3,
                    "warmup_steps": 1000,
                    "gradient_clip": 1.0,
                },
                "quality": {
                    "batch_size": 32,
                    "learning_rate": 3e-4,
                    "warmup_steps": 5000,
                    "gradient_clip": 0.5,
                },
            }
            if profile in presets:
                for key, value in presets[profile].items():
                    if data.get(key) is None:
                        data[key] = value
        super().__init__(**data)


class RuntimeConfig(BaseModel):
    """Simplified runtime configuration."""

    # Execution mode
    mode: Literal["local", "ray", "kubernetes"] = "local"
    device: Literal["cpu", "cuda", "mps", "auto"] = "auto"

    # Ray settings (only used when mode='ray')
    ray_address: Optional[str] = None
    ray_num_workers: int = 2

    # Monitoring
    use_mlflow: bool = True
    use_wandb: bool = False
    use_aim: bool = False
    experiment_name: str = "diffusion_experiment"

    # Checkpointing
    checkpoint_dir: Path = Path("./checkpoints")
    checkpoint_interval: int = 5000
    keep_last_n: int = 3


class SimplifiedConfig(BaseModel):
    """Top-level simplified configuration with exactly 3 levels."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @classmethod
    def from_preset(cls, preset: str) -> "SimplifiedConfig":
        """Create configuration from a preset name."""
        presets = {
            "debug": {
                "model": {"size": "small"},
                "training": {"profile": "fast", "max_steps": 100},
                "runtime": {"mode": "local", "use_mlflow": False},
            },
            "research": {
                "model": {"size": "medium"},
                "training": {"profile": "balanced"},
                "runtime": {"mode": "ray", "use_mlflow": True},
            },
            "production": {
                "model": {"size": "large", "dropout": 0.0},
                "training": {"profile": "quality"},
                "runtime": {"mode": "kubernetes", "use_mlflow": True, "use_aim": True},
            },
            "benchmark": {
                "model": {"size": "medium", "use_flash_attention": True},
                "training": {"profile": "fast", "max_steps": 10000},
                "runtime": {"mode": "local", "device": "cuda"},
            },
        }

        if preset not in presets:
            raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")

        return cls(**presets[preset])

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "SimplifiedConfig":
        """Load configuration from YAML file."""
        from ..utils import ConfigLoader

        data = ConfigLoader.load_config(path)
        return cls(**data)

    def to_yaml(self, path: Union[str, Path]):
        """Save configuration to YAML file."""
        # Convert Path objects to strings for YAML serialization
        data = self.dict()
        for section in data.values():
            if isinstance(section, dict):
                for key, value in section.items():
                    if isinstance(value, Path):
                        section[key] = str(value)

        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)

    def to_flat_dict(self) -> Dict[str, Any]:
        """Convert to flat dictionary for compatibility with existing code.

        Returns:
            Dictionary with flattened keys like 'model.vocab_size', 'training.batch_size'.
        """
        flat = {}
        for section_name, section in self.dict().items():
            for key, value in section.items():
                flat[f"{section_name}.{key}"] = value
        return flat

    def validate_compatibility(self):
        """Validate that configuration is internally consistent.

        Performs cross-validation checks and automatically fixes common issues:
        - Sets Ray address to 'auto' if not specified
        - Falls back to CPU if CUDA is requested but not available
        - Enables Aim for Kubernetes deployments

        Returns:
            Self for method chaining.
        """
        # Check Ray settings
        if self.runtime.mode == "ray" and not self.runtime.ray_address:
            self.runtime.ray_address = "auto"

        # Check device compatibility
        if self.runtime.device == "cuda" and self.runtime.mode == "local":
            import torch

            if not torch.cuda.is_available():
                self.runtime.device = "cpu"

        # Check monitoring compatibility
        if self.runtime.mode == "kubernetes":
            # In k8s, prefer Aim over MLflow for better integration
            self.runtime.use_aim = True

        return self


# Preset configurations as YAML templates
PRESET_TEMPLATES = {
    "debug": """
# Debug configuration - for quick testing
model:
  type: sedd
  size: small
  dropout: 0.1

training:
  profile: fast
  max_steps: 100
  val_interval: 50

runtime:
  mode: local
  device: auto
  use_mlflow: false
  experiment_name: debug_test
""",
    "research": """
# Research configuration - balanced for experimentation
model:
  type: sedd
  size: medium
  use_flash_attention: true
  use_rotary: true

training:
  profile: balanced
  max_steps: 100000
  val_interval: 1000

runtime:
  mode: ray
  device: auto
  use_mlflow: true
  use_wandb: false
  experiment_name: sedd_research
""",
    "production": """
# Production configuration - optimized for quality
model:
  type: sedd
  size: large
  dropout: 0.0
  use_flash_attention: true

training:
  profile: quality
  max_steps: 500000
  val_interval: 5000

runtime:
  mode: kubernetes
  device: cuda
  use_mlflow: true
  use_aim: true
  experiment_name: sedd_production
  checkpoint_interval: 10000
  keep_last_n: 5
""",
    "custom_example": """
# Custom configuration example
model:
  type: mercury
  size: custom
  vocab_size: 50257
  num_layers: 16
  embed_dim: 896
  num_heads: 14
  use_memory: true

training:
  profile: custom
  batch_size: 48
  learning_rate: 5e-4
  warmup_steps: 2000
  gradient_clip: 0.8
  max_steps: 200000

runtime:
  mode: ray
  ray_address: ray://<gpu-host>:10001
  ray_num_workers: 4
  use_mlflow: true
  experiment_name: mercury_custom
""",
}


def create_preset_files(output_dir: Path = Path("configs/presets")):
    """Create preset configuration files from templates.

    Args:
        output_dir: Directory to create preset files in. Defaults to 'configs/presets'.

    Creates YAML files for each preset template (debug, research, production, custom_example).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, content in PRESET_TEMPLATES.items():
        path = output_dir / f"{name}.yaml"
        path.write_text(content.strip())
        print(f"Created preset: {path}")


# Conversion utilities for existing configs
def convert_legacy_config(old_config: Dict[str, Any]) -> SimplifiedConfig:
    """Convert legacy nested configuration to simplified format."""

    # Extract model settings
    model_config = old_config.get("model", {})
    model = ModelConfig(
        type=model_config.get("type", "sedd"),
        size="custom",  # Since we're converting, assume custom
        vocab_size=model_config.get("vocab_size", 50257),
        num_layers=model_config.get("num_layers"),
        embed_dim=model_config.get("d_model") or model_config.get("embed_dim"),
        num_heads=model_config.get("num_heads"),
        dropout=model_config.get("dropout", 0.1),
        use_flash_attention=model_config.get("use_flash_attn", True),
    )

    # Extract training settings
    train_config = old_config.get("training", {})
    training = TrainingConfig(
        profile="custom",
        batch_size=train_config.get("batch_size"),
        learning_rate=train_config.get("lr") or train_config.get("learning_rate"),
        max_steps=train_config.get("max_steps", 100000),
        warmup_steps=train_config.get("warmup_steps"),
        gradient_clip=train_config.get("gradient_clip_val"),
    )

    # Extract runtime settings
    runtime_config = old_config.get("trainer", {}) or old_config.get("runtime", {})
    runtime = RuntimeConfig(
        mode="ray" if old_config.get("use_ray") else "local",
        device=runtime_config.get("accelerator", "auto"),
        use_mlflow=old_config.get("experiment", {}).get("use_mlflow", True),
        use_wandb=old_config.get("experiment", {}).get("use_wandb", False),
        experiment_name=old_config.get("experiment", {}).get("name", "converted_experiment"),
    )

    return SimplifiedConfig(model=model, training=training, runtime=runtime)


if __name__ == "__main__":
    # Example usage
    print("Creating configuration presets...")
    create_preset_files()

    print("\nExample: Loading research preset")
    config = SimplifiedConfig.from_preset("research")
    print(config.model)
    print(config.training)

    print("\nExample: Custom configuration")
    custom = SimplifiedConfig(
        model=ModelConfig(type="mercury", size="large"),
        training=TrainingConfig(profile="quality", max_steps=200000),
        runtime=RuntimeConfig(mode="kubernetes", use_aim=True),
    )
    print(custom)
