#!/usr/bin/env python3
"""
Launch SEDD Training with Exercism Dataset
Phase 1: Foundation training with score entropy loss
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))


def create_phase1_config():
    """Create configuration for Phase 1 SEDD foundation training"""
    return {
        "experiment": {
            "name": f"sedd_exercism_phase1_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "phase": "foundation",
            "description": "SEDD foundation training with score entropy loss",
            "tags": ["sedd", "exercism", "phase1", "foundation"],
        },
        # Model configuration (SEDD only, no memory yet)
        "model": {
            "type": "sedd_base",
            "vocab_size": 50257,  # GPT-2 tokenizer
            "hidden_size": 768,
            "num_layers": 12,
            "num_heads": 12,
            "intermediate_size": 3072,
            "dropout": 0.1,
            "max_position_embeddings": 512,  # Start small
            # Memory disabled for Phase 1
            "memory_enabled": False,
            "titans_config": None,
        },
        # Diffusion configuration
        "diffusion": {
            "timesteps": 1000,
            "schedule_type": "uniform",  # Q_uniform for discrete diffusion
            "beta_start": 0.0001,
            "beta_end": 0.02,
            "discrete": True,
            "transition_matrix": "uniform",  # or "absorb"
        },
        # SEDD-specific configuration
        "sedd": {
            "loss_type": "score_entropy",
            "parameterization": "ratio",  # Predict p(x)/q(x)
            "score_network": {
                "time_embed_dim": 128,
                "use_concrete_score": True,
                "normalize_ratios": True,
            },
            "sampling": {
                "method": "tweedie",
                "tau_leaping": True,
                "predictor_steps": 100,
                "corrector_steps": 0,
            },
        },
        # Dataset configuration
        "dataset": {
            "name": "exercism_v2",
            "languages": [
                "python",
                "javascript",
                "rust",
                "go",
                "java",
            ],  # Start with 5 core languages
            "paradigms": None,  # Use all paradigms
            "max_length": 512,  # Start with shorter sequences
            "min_length": 20,
            "tokenizer": "gpt2",
            "cache_dir": "./data/exercism_cache",
            "num_workers": 4,
        },
        # Training configuration
        "training": {
            "batch_size": 64,  # Smaller for initial training
            "learning_rate": 4e-4,
            "warmup_steps": 2000,
            "max_steps": 50000,  # Phase 1 target
            "gradient_accumulation_steps": 2,
            "fp16": True,
            "gradient_checkpointing": True,
            "save_every": 2500,
            "eval_every": 500,
            "log_every": 50,
            # Learning rate schedule
            "lr_scheduler": "cosine",
            "lr_min": 1e-5,
        },
        # Ray configuration (local testing first)
        "ray": {
            "address": "ray://<gpu-host>:30001",
            "num_workers": 1,  # Start with single GPU
            "use_gpu": True,
            "resources_per_worker": {
                "CPU": 4,
                "GPU": 1,
            },
            "runtime_env": {
                "working_dir": ".",
                "pip": [
                    "torch>=2.0.0",
                    "transformers>=4.30.0",
                    "datasets>=2.14.0",
                    "tqdm",
                    "numpy",
                    "pyyaml",
                ],
            },
        },
        # Logging configuration
        "logging": {
            "log_dir": "./logs/sedd_phase1",
            "tensorboard": True,
            "wandb": {
                "project": None,  # Disabled for now
                "entity": None,
            },
            "mlflow": {
                "tracking_uri": None,  # Will add when available
                "experiment_name": "sedd_phase1",
            },
            "aim": {
                "repo": None,  # Will add when available
                "experiment": "sedd_phase1",
            },
        },
        # Checkpointing
        "checkpoint": {
            "save_dir": "./checkpoints/sedd_phase1",
            "keep_last_n": 3,
            "save_optimizer": True,
            "save_scheduler": True,
        },
        # Evaluation configuration
        "evaluation": {
            "compute_perplexity": True,
            "compute_loss_components": True,
            "sample_during_eval": True,
            "num_eval_samples": 5,
            "eval_batch_size": 32,
        },
        # Multi-modal preparation (for future phases)
        "multimodal": {
            "enabled": False,  # Phase 1 is text-only
            "vision_encoder": None,
            "future_modalities": ["code", "math", "vision"],
            "notes": "FastVLM-style efficient encoding planned for Phase 4",
        },
    }


def launch_training(config_path: str, local: bool = False):
    """Launch SEDD training with given configuration"""
    import ray

    from train_sedd_production import main as train_main

    # Load config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    print(f"🚀 Launching SEDD Phase 1 Training")
    print(f"📊 Experiment: {config['experiment']['name']}")
    print(f"🔧 Model: {config['model']['type']}")
    print(
        f"📚 Dataset: {config['dataset']['name']} with {len(config['dataset']['languages'])} languages"
    )
    print(f"🎯 Training for {config['training']['max_steps']} steps")

    if local:
        print("🏠 Running locally (no Ray cluster)")
        # Modify config for local execution
        config["ray"]["address"] = None
        config["ray"]["num_workers"] = 1
    else:
        print(f"☁️  Using Ray cluster at {config['ray']['address']}")

    # Create necessary directories
    os.makedirs(config["checkpoint"]["save_dir"], exist_ok=True)
    os.makedirs(config["logging"]["log_dir"], exist_ok=True)

    # Save config
    config_save_path = Path(config["logging"]["log_dir"]) / "training_config.yaml"
    with open(config_save_path, "w") as f:
        yaml.dump(config, f, indent=2)
    print(f"💾 Config saved to {config_save_path}")

    # Launch training
    print("\n🎯 Starting training...")
    train_main(config_path=config_save_path, local=local)


def main():
    parser = argparse.ArgumentParser(description="Launch SEDD Phase 1 Training")
    parser.add_argument("--local", action="store_true", help="Run locally without Ray cluster")
    parser.add_argument("--custom-config", type=str, help="Path to custom config file")
    parser.add_argument(
        "--dry-run", action="store_true", help="Just create config without training"
    )
    args = parser.parse_args()

    if args.custom_config:
        config_path = args.custom_config
    else:
        # Create Phase 1 config
        config = create_phase1_config()
        config_path = f"configs/sedd_phase1_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"

        os.makedirs("configs", exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(config, f, indent=2)

        print(f"✅ Created config: {config_path}")

    if args.dry_run:
        print("🔍 Dry run complete. Config created but training not started.")
        print(f"📄 To start training, run: python {__file__} --custom-config {config_path}")
    else:
        launch_training(config_path, local=args.local)


if __name__ == "__main__":
    main()
