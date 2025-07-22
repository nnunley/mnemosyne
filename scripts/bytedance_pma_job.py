#!/usr/bin/env python3
"""
ByteDance PMA Training Job with SmolLM3 Schedule
Runs directly as a Ray job submission
"""
import os
import sys
from pathlib import Path

import mlflow
import torch
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def main():
    print("🚀 Starting ByteDance PMA training with SmolLM3 schedule")

    # Configuration
    config_path = project_root / "configs" / "staged_training_production.yaml"
    experiment_name = "sedd-bytedance-pma"

    # Environment setup
    os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
    os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment_name
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Use available GPU

    print(f"📋 Configuration:")
    print(f"  - Config: {config_path}")
    print(f"  - Experiment: {experiment_name}")
    print(f"  - MLflow: {os.environ['MLFLOW_TRACKING_URI']}")
    print(f"  - GPU: {torch.cuda.is_available()}")

    # Import training modules after environment setup
    from src.config.config_loader import load_config
    from src.training.staged_trainer import MultiStageTrainer

    # Load configuration
    print("🔧 Loading configuration...")
    config = load_config(str(config_path))

    # Override experiment name
    if "logging" in config and "mlflow" in config["logging"]:
        config["logging"]["mlflow"]["experiment_name"] = experiment_name

    print("🏗️ Creating multi-stage trainer...")
    trainer = MultiStageTrainer(model_config=config, stages_config=config)

    print("🔥 Starting ByteDance PMA training...")
    print("  - Stage 1: Foundation (100B tokens)")
    print("  - Stage 2: Refinement (50B tokens)")
    print("  - Stage 3: Specialization (20B tokens)")
    print("  - Model merging at steps: 20k, 40k, 60k")

    # Start training
    trainer.train()

    print("✅ Training completed!")


if __name__ == "__main__":
    main()
