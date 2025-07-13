"""
Network-Aware Titans Configuration

Automatically adapts to your network setup (local vs Tailscale).
Integrates with the network manager for seamless operation.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

from .network_config import get_network_manager, get_titans_endpoints
from .mnemosyne_config_v2 import (
    DiffusionConfig,
    MemoryConfig,
    ModelConfig,
    OptimizationConfig,
    MnemosyneConfig,
    MnemosynePresets,
    TrainingConfig,
)


@dataclass
class NetworkAwareTrainingConfig(TrainingConfig):
    """Training config that auto-discovers network endpoints."""

    def __post_init__(self):
        """Auto-configure network endpoints after initialization."""
        self._configure_networking()

    def _configure_networking(self):
        """Configure networking automatically."""
        try:
            endpoints = get_titans_endpoints()

            # Update Ray address
            self.ray_address = endpoints.get("ray_address", "ray://localhost:6379")

            # Update MLflow URI
            self.mlflow_tracking_uri = endpoints.get("mlflow_uri", "http://localhost:5000")

            # Update checkpoint storage
            if "seaweedfs" in endpoints:
                self.checkpoint_dir = endpoints["seaweedfs"] + "/checkpoints/titans"
            elif "minio" in endpoints:
                self.checkpoint_dir = endpoints["minio"] + "/checkpoints/titans"
            else:
                self.checkpoint_dir = "./checkpoints/titans"

        except Exception as e:
            print(f"Warning: Could not auto-configure networking: {e}")
            print("Using default local settings")


@dataclass
class NetworkAwareTitansConfig(MnemosyneConfig):
    """Titans config with automatic network discovery."""

    training: NetworkAwareTrainingConfig = field(default_factory=NetworkAwareTrainingConfig)

    def refresh_networking(self):
        """Refresh network configuration."""
        get_network_manager().refresh_discovery()
        self.training._configure_networking()

    def print_network_status(self):
        """Print current network configuration."""
        get_network_manager().print_status()


class NetworkAwareTitansPresets:
    """Presets that work with your network setup."""

    @staticmethod
    def FAST():
        """Fast configuration with auto-networking."""
        return NetworkAwareTitansConfig(
            model=ModelConfig(dim=1024, layers=12, heads=16),
            memory=MemoryConfig(capacity=10_000, update_frequency=500),
            training=NetworkAwareTrainingConfig(
                batch_size=64,
                num_workers=2,
                # Networking auto-configured in __post_init__
            ),
            diffusion=DiffusionConfig(sampling_steps=10),
        )

    @staticmethod
    def BALANCED():
        """Balanced configuration with auto-networking."""
        return NetworkAwareTitansConfig()

    @staticmethod
    def ACCURATE():
        """High-quality configuration with auto-networking."""
        return NetworkAwareTitansConfig(
            model=ModelConfig(dim=4096, layers=32),
            memory=MemoryConfig(capacity=2_000_000, update_frequency=50),
            training=NetworkAwareTrainingConfig(
                batch_size=16,
                gradient_clip=0.5,
                # Networking auto-configured
            ),
            diffusion=DiffusionConfig(sampling_steps=100),
        )

    @staticmethod
    def DISTRIBUTED():
        """Optimized for your Ray cluster."""
        return NetworkAwareTitansConfig(
            training=NetworkAwareTrainingConfig(
                num_workers=8,
                resources_per_worker={"CPU": 4, "GPU": 1},
                batch_size=128,
                # Ray address auto-discovered
            ),
            memory=MemoryConfig(capacity=500_000),
        )


# Convenience function for quick setup
def create_titans_config(preset="balanced", **overrides):
    """
    Create a Titans config with automatic networking.

    Args:
        preset: "fast", "balanced", "accurate", or "distributed"
        **overrides: Any config values to override

    Returns:
        NetworkAwareTitansConfig with networking configured

    Example:
        config = create_titans_config(
            "balanced",
            memory_capacity=50000,
            batch_size=32
        )
    """
    preset_map = {
        "fast": NetworkAwareTitansPresets.FAST,
        "balanced": NetworkAwareTitansPresets.BALANCED,
        "accurate": NetworkAwareTitansPresets.ACCURATE,
        "distributed": NetworkAwareTitansPresets.DISTRIBUTED,
    }

    if preset not in preset_map:
        raise ValueError(f"Unknown preset: {preset}. Choose from {list(preset_map.keys())}")

    config = preset_map[preset]()

    # Apply overrides
    for key, value in overrides.items():
        if "." in key:
            # Handle nested config (e.g., "memory.capacity")
            parts = key.split(".")
            obj = config
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], value)
        else:
            # Handle direct attributes
            setattr(config, key, value)

    return config


if __name__ == "__main__":
    # Test the network-aware configuration
    print("=== Testing Network-Aware Titans Configuration ===")

    # Create a config
    config = create_titans_config("balanced")

    # Show network status
    config.print_network_status()

    # Show the configured endpoints
    print(f"\nRay Address: {config.training.ray_address}")
    print(f"MLflow URI: {config.training.mlflow_tracking_uri}")
    print(f"Checkpoint Dir: {config.training.checkpoint_dir}")

    # Test with overrides
    print("\n=== Testing with Overrides ===")
    custom_config = create_titans_config("fast", memory_capacity=25000, batch_size=16)

    print(f"Memory Capacity: {custom_config.memory.capacity}")
    print(f"Batch Size: {custom_config.training.batch_size}")
    print(f"Model Dim: {custom_config.model.dim}")
