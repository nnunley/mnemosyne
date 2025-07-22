#!/bin/bash
# Submit Ray job with automatic source code packaging

set -e

echo "🚀 Submitting Ray job with automatic source packaging"
echo "=================================================="

# Default values
CONFIG_FILE="${1:-configs/stage1_minimal.yaml}"
RAY_ADDRESS="${2:-ray://<gpu-host>:31010}"
EXPERIMENT_NAME="${3:-sedd-dev}"  # Stable experiment name

echo "📋 Job Configuration:"
echo "  Config: $CONFIG_FILE"
echo "  Ray Address: $RAY_ADDRESS"
echo "  Experiment: $EXPERIMENT_NAME"
echo ""

# Create a simple Python script that uses Ray's runtime_env
cat > /tmp/submit_ray_job.py << 'EOF'
import ray
import os
import sys

# Get arguments
config_file = sys.argv[1] if len(sys.argv) > 1 else "configs/stage1_minimal.yaml"
ray_address = sys.argv[2] if len(sys.argv) > 2 else "ray://<gpu-host>:31010"
experiment_name = sys.argv[3] if len(sys.argv) > 3 else "sedd-dev"

print(f"🔗 Connecting to Ray at {ray_address}")

# Ray will automatically package the current directory
ray.init(
    address=ray_address,
    runtime_env={
        "working_dir": ".",  # Ray packages current directory
        "pip": [
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "datasets>=2.14.0",
            "mlflow",
            "pyyaml",
            "jinja2",
            "einops",
            "torchmetrics",
            "accelerate"
        ],
        "env_vars": {
            "PYTHONPATH": ".",
            "MLFLOW_TRACKING_URI": "http://mlflow-server.mlflow.svc.cluster.local:5000",
            "MLFLOW_EXPERIMENT_NAME": experiment_name
        }
    }
)

print(f"✅ Connected to Ray cluster")
print(f"📊 Available resources: {ray.available_resources()}")

# Import and run training after Ray is initialized
# This ensures the code is available on all nodes
@ray.remote(num_gpus=1)
def run_training():
    # These imports happen on the Ray worker with the packaged code
    from src.config.config_loader import load_config
    from src.training.staged_trainer import MultiStageTrainer

    print(f"🔧 Loading config from {config_file}")
    config = load_config(config_file)

    print("🏗️ Creating trainer...")
    trainer = MultiStageTrainer(
        model_config=config,
        stages_config=config
    )

    print("🔥 Starting training...")
    trainer.train()

    return "Training completed!"

# Submit the training job
print("📤 Submitting training job to Ray...")
result = ray.get(run_training.remote())
print(f"✅ {result}")

ray.shutdown()
EOF

# Run the submission script
echo "📦 Ray will automatically package and distribute your code"
echo "🚀 Submitting job..."
python /tmp/submit_ray_job.py "$CONFIG_FILE" "$RAY_ADDRESS" "$EXPERIMENT_NAME"
