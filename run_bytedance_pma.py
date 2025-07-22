#!/usr/bin/env python3
"""
Simple ByteDance PMA training runner
"""
import os
import sys

import torch

# Set environment variables
os.environ["PYTHONPATH"] = "."
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sedd-bytedance-pma"

print("🚀 ByteDance PMA Training with SmolLM3 Schedule")
print("=" * 50)
print(f"📊 MLflow Experiment: sedd-bytedance-pma")
print(f"🔧 Config: staged_training_production.yaml")
print(f"🖥️  GPU Available: {torch.cuda.is_available()}")
print(f"📦 GPU Count: {torch.cuda.device_count()}")
print("=" * 50)

# Import and run the staged trainer
try:
    import yaml

    from src.config.training_config import TrainingConfigComplete
    from src.training.staged_trainer import MultiStageTrainer

    # Load config
    with open("configs/staged_training_production.yaml", "r") as f:
        config_dict = yaml.safe_load(f)

    # Create config object
    config = TrainingConfigComplete(**config_dict)

    # Create trainer
    print("🏗️  Creating multi-stage trainer...")
    trainer = MultiStageTrainer(model_config=config, stages_config=config)

    print("🔥 Starting training...")
    print("  - Stage 1: Foundation (100B tokens)")
    print("  - Stage 2: Refinement (50B tokens)")
    print("  - Stage 3: Specialization (20B tokens)")
    print("  - ByteDance PMA merging at 20k, 40k, 60k steps")

    # Start training
    trainer.train()

    print("✅ Training completed!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
