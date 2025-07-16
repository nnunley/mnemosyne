#!/usr/bin/env python3
"""Example showing how to use the new simplified architecture.

This demonstrates:
1. Loading configurations from presets
2. Creating models with shared components
3. Training with the simplified API
4. Converting from legacy configurations
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

import torch

from src.config.simplified_config import SimplifiedConfig, convert_legacy_config
from src.models.components import create_model_from_config
from src.models.refactored_sedd import create_sedd_model


def demo_preset_loading():
    """Demonstrate loading different presets."""
    print("=== Preset Loading Demo ===")

    for preset in ["debug", "research", "production"]:
        print(f"\n{preset.upper()} preset:")
        config = SimplifiedConfig.from_preset(preset)
        print(f"  Model: {config.model.type} ({config.model.size})")
        print(f"  Training: {config.training.profile}")
        print(f"  Runtime: {config.runtime.mode}")

        # Show actual parameters
        if hasattr(config.model, "num_layers") and config.model.num_layers:
            print(
                f"  Architecture: {config.model.num_layers}L x {config.model.embed_dim}D x {config.model.num_heads}H"
            )


def demo_model_creation():
    """Demonstrate creating models with shared components."""
    print("\n=== Model Creation Demo ===")

    # Create different sized models
    for size in ["small", "medium", "large"]:
        # Create fresh config for each size
        config = SimplifiedConfig(
            model={"type": "sedd", "size": size},
            training={"profile": "balanced"},
            runtime={"mode": "local"},
        )

        model = create_sedd_model(config)
        param_count = sum(p.numel() for p in model.parameters())

        print(f"{size.upper()} model: {param_count:,} parameters")
        print(f"  Layers: {config.model.num_layers}")
        print(f"  Embed dim: {config.model.embed_dim}")
        print(f"  Heads: {config.model.num_heads}")


def demo_custom_configuration():
    """Demonstrate custom configuration."""
    print("\n=== Custom Configuration Demo ===")

    # Create completely custom config
    config = SimplifiedConfig(
        model={
            "type": "sedd",
            "size": "custom",
            "vocab_size": 32000,
            "num_layers": 16,
            "embed_dim": 896,
            "num_heads": 14,
            "use_flash_attention": True,
            "dropout": 0.05,
        },
        training={
            "profile": "custom",
            "batch_size": 48,
            "learning_rate": 5e-4,
            "max_steps": 200000,
            "warmup_steps": 2000,
        },
        runtime={
            "mode": "ray",
            "device": "cuda",
            "use_mlflow": True,
            "use_aim": True,
            "experiment_name": "custom_sedd_experiment",
        },
    )

    print("Custom configuration created:")
    print(f"  Model: {config.model.num_layers}L x {config.model.embed_dim}D")
    print(f"  Training: {config.training.batch_size} batch, {config.training.learning_rate} lr")
    print(f"  Runtime: {config.runtime.mode} mode on {config.runtime.device}")

    # Save and reload
    config_path = Path("custom_config.yaml")
    config.to_yaml(config_path)

    loaded_config = SimplifiedConfig.from_yaml(config_path)
    print(f"  Saved and reloaded successfully: {loaded_config.runtime.experiment_name}")

    # Clean up
    config_path.unlink()


def demo_training_simulation():
    """Demonstrate training with new architecture."""
    print("\n=== Training Simulation Demo ===")

    config = SimplifiedConfig.from_preset("debug")  # Small for demo
    model = create_sedd_model(config)

    print(f"Created {config.model.size} model for training")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Simulate training data
    batch_size = config.training.batch_size or 32
    seq_len = 64
    x = torch.randint(0, config.model.vocab_size, (batch_size, seq_len))

    # Forward pass
    loss = model.loss(x)
    print(f"  Initial loss: {loss.item():.4f}")

    # Backward pass
    optimizer_config = model.configure_optimizers()
    optimizer = optimizer_config["optimizer"]

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Check loss again
    with torch.no_grad():
        new_loss = model.loss(x)
    print(f"  Loss after 1 step: {new_loss.item():.4f}")

    # Test sampling
    print("\n  Testing sampling...")
    with torch.no_grad():
        samples = model.sample((2, seq_len), num_steps=10, temperature=1.0)
    print(f"  Generated samples shape: {samples.shape}")
    print(f"  Sample tokens: {samples[0, :10].tolist()}")


def demo_legacy_conversion():
    """Demonstrate converting legacy configurations."""
    print("\n=== Legacy Configuration Conversion Demo ===")

    # Simulate old-style config
    legacy_config = {
        "model": {
            "type": "sedd",
            "d_model": 512,
            "num_layers": 8,
            "num_heads": 8,
            "vocab_size": 50257,
            "dropout": 0.1,
            "use_flash_attn": True,
        },
        "training": {
            "batch_size": 64,
            "lr": 1e-3,
            "max_steps": 50000,
            "warmup_steps": 1000,
            "gradient_clip_val": 1.0,
        },
        "trainer": {"accelerator": "gpu"},
        "experiment": {"name": "legacy_experiment", "use_mlflow": True, "use_wandb": False},
        "use_ray": True,
    }

    print("Legacy config structure:")
    for key, value in legacy_config.items():
        if isinstance(value, dict):
            print(f"  {key}: {len(value)} settings")
        else:
            print(f"  {key}: {value}")

    # Convert to new format
    new_config = convert_legacy_config(legacy_config)
    print("\nConverted to simplified config:")
    print(f"  Model: {new_config.model.type} with {new_config.model.embed_dim}D")
    print(f"  Training: {new_config.training.batch_size} batch size")
    print(f"  Runtime: {new_config.runtime.mode} mode")


def demo_config_validation():
    """Demonstrate configuration validation."""
    print("\n=== Configuration Validation Demo ===")

    config = SimplifiedConfig.from_preset("research")

    # Test different runtime modes
    print("Testing runtime mode compatibility:")

    for mode in ["local", "ray", "kubernetes"]:
        config.runtime.mode = mode
        config.validate_compatibility()
        print(f"  {mode}: ✓ validated")

        if mode == "ray":
            print(f"    Ray address: {config.runtime.ray_address}")
        elif mode == "kubernetes":
            print(f"    Use Aim: {config.runtime.use_aim}")


def demo_flat_dict_conversion():
    """Demonstrate flat dictionary conversion for compatibility."""
    print("\n=== Flat Dictionary Conversion Demo ===")

    config = SimplifiedConfig.from_preset("research")
    flat = config.to_flat_dict()

    print("Config converted to flat dictionary:")
    for key, value in sorted(flat.items()):
        if key.startswith("model."):
            print(f"  {key}: {value}")

    print(f"\nTotal flat keys: {len(flat)}")


def main():
    """Run all demos."""
    print("🏗️  New Architecture Demo")
    print("=" * 50)

    demo_preset_loading()
    demo_model_creation()
    demo_custom_configuration()
    demo_training_simulation()
    demo_legacy_conversion()
    demo_config_validation()
    demo_flat_dict_conversion()

    print("\n✅ All demos completed successfully!")
    print("\nKey benefits of new architecture:")
    print("  • Simplified 3-level configuration")
    print("  • Preset-based quick setup")
    print("  • Shared transformer components")
    print("  • Type-safe configuration with validation")
    print("  • Easy conversion from legacy configs")
    print("  • Consistent interfaces across models")


if __name__ == "__main__":
    main()
