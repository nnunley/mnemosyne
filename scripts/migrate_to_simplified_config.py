#!/usr/bin/env python3
"""
Migrate from complex Titans configuration to simplified version.

This script helps convert existing configurations and checkpoints to use
the simplified surprise policy system.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

from src.config.simplified_surprise_config import (
    SimplifiedMnemosyneConfig,
    migrate_from_complex_config,
)
from src.config.mnemosyne_config import SurprisePolicyConfig, MnemosyneConfig
from src.models.simplified_memory import SimplifiedMemoryModule
from src.models.mnemosyne_memory import NeuralMemoryModule


def migrate_config_file(input_path: Path, output_path: Path) -> SimplifiedMnemosyneConfig:
    """Migrate a configuration file to simplified format."""
    print(f"📖 Reading configuration from {input_path}")

    # Load old config
    if input_path.suffix == ".json":
        with open(input_path, "r") as f:
            config_dict = json.load(f)
    else:  # yaml
        with open(input_path, "r") as f:
            config_dict = yaml.safe_load(f)

    # Create old config object
    old_config = MnemosyneConfig(**config_dict.get("model", {}))

    # Migrate to simplified
    new_config = migrate_from_complex_config(old_config)

    # Save new config
    config_dict = {
        "model_dim": new_config.model_dim,
        "vocab_size": new_config.vocab_size,
        "num_layers": new_config.num_layers,
        "num_heads": new_config.num_heads,
        "memory_dim": new_config.memory_dim,
        "memory_capacity": new_config.memory_capacity,
        "memory_layers": new_config.memory_layers,
        "memory_integration": new_config.memory_integration,
        "learning_rate": new_config.learning_rate,
        "batch_size": new_config.batch_size,
        "use_flash_attention": new_config.use_flash_attention,
        "gradient_checkpointing": new_config.gradient_checkpointing,
        "surprise_config": {
            "surprise_method": new_config.surprise_config.surprise_method,
            "surprise_threshold": new_config.surprise_config.surprise_threshold,
            "surprise_window": new_config.surprise_config.surprise_window,
            "memory_priority": new_config.surprise_config.memory_priority,
            "memory_decay_rate": new_config.surprise_config.memory_decay_rate,
            "use_content_awareness": new_config.surprise_config.use_content_awareness,
            "content_boost": new_config.surprise_config.content_boost,
            "enable_adaptation": new_config.surprise_config.enable_adaptation,
            "adaptation_rate": new_config.surprise_config.adaptation_rate,
            "adaptation_window": new_config.surprise_config.adaptation_window,
        },
    }

    print(f"💾 Saving simplified configuration to {output_path}")
    if output_path.suffix == ".json":
        with open(output_path, "w") as f:
            json.dump(config_dict, f, indent=2)
    else:  # yaml
        with open(output_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    return new_config


def migrate_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
    old_config: MnemosyneConfig,
    new_config: SimplifiedMnemosyneConfig,
):
    """Migrate model checkpoint to use simplified memory module."""
    print(f"📦 Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Extract old state dict
    old_state_dict = checkpoint.get("model_state_dict", checkpoint)

    # Create mapping between old and new parameter names
    name_mapping = {
        # Memory encoder stays mostly the same
        "memory_encoder": "memory_encoder",
        "memory_decoder": None,  # Removed in simplified version
        # Surprise networks
        "surprise_net": "surprise_net",
        # Query/retrieval networks
        "query_net": "query_projection",
        "key_net": None,  # Simplified retrieval
        "value_net": None,  # Simplified retrieval
        # Integration
        "update_gate": None,  # Removed
        "decay_net": None,  # Simplified to config
        # Layer norm stays the same
        "layer_norm": None,  # Removed in simplified
    }

    # Create new state dict
    new_state_dict = {}

    for old_name, old_param in old_state_dict.items():
        # Skip non-memory parameters
        if not any(module in old_name for module in name_mapping.keys()):
            new_state_dict[old_name] = old_param
            continue

        # Map memory module parameters
        if "memory_module" in old_name:
            # Extract the specific component
            parts = old_name.split(".")
            component = None
            for part in parts:
                if part in name_mapping:
                    component = part
                    break

            if component and name_mapping[component]:
                new_name = old_name.replace(component, name_mapping[component])

                # Special handling for query projection
                if component == "query_net" and "query_projection" in new_name:
                    new_state_dict[new_name] = old_param
                elif component == "memory_encoder":
                    new_state_dict[new_name] = old_param
                elif component == "surprise_net":
                    new_state_dict[new_name] = old_param

    # Add integration gate parameters if using gate method
    if new_config.memory_integration == "gate" and old_config.integration_method == "MAG":
        # Try to reuse old gate parameters
        for old_name, old_param in old_state_dict.items():
            if "gate" in old_name and "memory_module" in old_name:
                new_name = old_name.replace("update_gate", "integration_gate")
                new_state_dict[new_name] = old_param

    # Update checkpoint
    checkpoint["model_state_dict"] = new_state_dict
    checkpoint["config"] = {"simplified": True, "config_dict": new_config.__dict__}

    print(f"💾 Saving migrated checkpoint to {output_path}")
    torch.save(checkpoint, output_path)

    return checkpoint


def print_migration_summary(old_config: MnemosyneConfig, new_config: SimplifiedMnemosyneConfig):
    """Print a summary of the migration."""
    print("\n📊 Migration Summary")
    print("=" * 50)

    print("\n🔧 Configuration Changes:")
    print(
        f"  Surprise thresholds: {old_config.surprise_threshold_low:.2f}/{old_config.surprise_threshold_medium:.2f}/{old_config.surprise_threshold_high:.2f} → {new_config.surprise_config.surprise_threshold:.2f} (unified)"
    )
    print(f"  Memory layers: {old_config.memory_num_layers} → {new_config.memory_layers}")
    print(f"  Integration: {old_config.integration_method} → {new_config.memory_integration}")
    print(
        f"  Adaptive decay: {old_config.memory_decay_adaptive} → {new_config.surprise_config.enable_adaptation}"
    )

    print("\n✨ New Features:")
    print(f"  Content awareness: {new_config.surprise_config.use_content_awareness}")
    print(f"  Memory priority: {new_config.surprise_config.memory_priority}")

    print("\n📉 Complexity Reduction:")
    old_params = (
        3
        + len(getattr(old_config, "surprise_methods", []))  # surprise thresholds
        + 4
        + 3  # decay parameters  # integration parameters
    )
    new_params = 9  # All SimplifiedSurpriseConfig parameters

    print(f"  Configuration parameters: {old_params} → {new_params}")
    print(f"  Reduction: {(1 - new_params/old_params)*100:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Migrate to simplified Titans configuration")
    parser.add_argument("--config", type=Path, help="Configuration file to migrate")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint file to migrate")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("migrated"),
        help="Output directory for migrated files",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show what would be migrated without doing it"
    )

    args = parser.parse_args()

    # Create output directory
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print("🚀 Titans Configuration Migration Tool")
    print("=" * 50)

    # Migrate configuration
    new_config = None
    if args.config:
        if args.config.exists():
            output_config = args.output_dir / f"simplified_{args.config.name}"

            if args.dry_run:
                print(f"Would migrate config: {args.config} → {output_config}")
            else:
                new_config = migrate_config_file(args.config, output_config)
                print("✅ Configuration migrated successfully!")
        else:
            print(f"❌ Configuration file not found: {args.config}")
            return 1

    # Migrate checkpoint
    if args.checkpoint:
        if args.checkpoint.exists():
            output_checkpoint = args.output_dir / f"simplified_{args.checkpoint.name}"

            if args.dry_run:
                print(f"Would migrate checkpoint: {args.checkpoint} → {output_checkpoint}")
            else:
                # Load configs if not already loaded
                if not new_config and args.config:
                    new_config = migrate_config_file(
                        args.config, args.output_dir / "temp_config.yaml"
                    )

                # For checkpoint migration, we need the old config
                # This is a simplified version - in practice you'd load it from the checkpoint
                old_config = MnemosyneConfig()

                migrate_checkpoint(args.checkpoint, output_checkpoint, old_config, new_config)
                print("✅ Checkpoint migrated successfully!")
        else:
            print(f"❌ Checkpoint file not found: {args.checkpoint}")
            return 1

    # Print summary
    if new_config and not args.dry_run:
        old_config = MnemosyneConfig()  # Default for comparison
        print_migration_summary(old_config, new_config)

    print("\n✨ Migration complete!")

    if not args.dry_run:
        print(f"\n📁 Migrated files saved to: {args.output_dir}")
        print("\n📝 Next steps:")
        print("1. Update your training scripts to use SimplifiedMnemosyneConfig")
        print("2. Import SimplifiedMemoryModule instead of NeuralMemoryModule")
        print("3. Test with a small training run to verify correctness")

    return 0


if __name__ == "__main__":
    exit(main())
