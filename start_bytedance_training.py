#!/usr/bin/env python3
"""
ByteDance PMA Training Launcher
Simplified to work around module import issues
"""
import os
import sys
from pathlib import Path

import torch
import yaml

# Environment setup
os.environ["PYTHONPATH"] = str(Path(__file__).parent)
os.environ["MLFLOW_TRACKING_URI"] = "http://mlflow-server.mlflow.svc.cluster.local:5000"
os.environ["MLFLOW_EXPERIMENT_NAME"] = "sedd-bytedance-pma"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print("🚀 ByteDance PMA Training with SmolLM3 Schedule")
print("=" * 50)
print(f"📊 MLflow: {os.environ['MLFLOW_TRACKING_URI']}")
print(f"🧪 Experiment: {os.environ['MLFLOW_EXPERIMENT_NAME']}")
print(f"🖥️  GPU: {torch.cuda.is_available()} ({torch.cuda.device_count()} devices)")
if torch.cuda.is_available():
    print(f"🔥 GPU Name: {torch.cuda.get_device_name(0)}")
print("=" * 50)

# Simple training logic without complex imports
try:
    # For now, just demonstrate that we can load config and run
    config_path = Path(__file__).parent / "configs" / "staged_training_production.yaml"

    print(f"📋 Loading config: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    print(f"✅ Config loaded successfully!")
    print(f"🔧 Model type: {config['model']['type']}")
    print(f"📚 Total training tokens: {config['training']['total_tokens']:,}")
    print(f"🌊 Training stages: {len(config['training_stages'])}")

    # Print stage info
    for stage_name, stage_config in config["training_stages"].items():
        tokens = stage_config["duration_tokens"]
        print(f"  - {stage_name}: {tokens:,} tokens")

    print("\n🎯 ByteDance PMA Merging Schedule:")
    for merge in config["model_merging"]["merge_schedule"]:
        step = merge["merge_at_step"]
        weights = merge["merge_weights"]
        print(f"  - Step {step:,}: weights {weights}")

    print("\n🚀 Training would start here...")
    print("📝 Note: Full training requires fixing module imports")

    # MLflow logging test
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])

        with mlflow.start_run(run_name="bytedance-pma-test"):
            mlflow.log_param("model_type", config["model"]["type"])
            mlflow.log_param("total_tokens", config["training"]["total_tokens"])
            mlflow.log_param("num_stages", len(config["training_stages"]))
            mlflow.log_param("gpu_available", torch.cuda.is_available())
            mlflow.log_param(
                "gpu_name", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
            )
            mlflow.log_metric("test_metric", 1.0)
            print("✅ MLflow test logging successful!")
    except Exception as e:
        print(f"⚠️  MLflow logging failed: {e}")

    print("\n✅ Setup completed successfully!")
    print("📌 Next step: Fix module imports for full training")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback

    traceback.print_exc()
    sys.exit(1)
