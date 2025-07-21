#!/bin/bash
# Script to package the code and run Stage 1 training on Ray cluster

echo "📦 Packaging diffusion model code..."

# Create a temporary directory for packaging
TEMP_DIR=$(mktemp -d)
echo "Using temp directory: $TEMP_DIR"

# Copy essential files
cp -r src $TEMP_DIR/
cp -r configs $TEMP_DIR/
cp train.py $TEMP_DIR/
cp -r data/exercism_cache $TEMP_DIR/data/exercism_cache 2>/dev/null || echo "No local data cache found"

# Create a tarball
cd $TEMP_DIR
tar -czf diffusion_model.tar.gz *
cd -

# Upload to Ray cluster (using kubectl cp)
echo "📤 Uploading code to Ray cluster..."
kubectl cp $TEMP_DIR/diffusion_model.tar.gz ray-cluster/sedd-ray-cluster-head:/tmp/diffusion_model.tar.gz

# Create the job script
kubectl exec sedd-ray-cluster-head -n ray-cluster -- bash -c 'cat > /tmp/run_stage1.py << "EOF"
import os
import subprocess
import sys

# Extract the code
print("📦 Extracting code...")
subprocess.run(["tar", "-xzf", "/tmp/diffusion_model.tar.gz", "-C", "/home/ray"], check=True)

# Add to Python path
sys.path.insert(0, "/home/ray")
os.chdir("/home/ray")

# Set environment variables
os.environ["MLFLOW_TRACKING_URI"] = "http://<gpu-host>:30500"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30333"
os.environ["AWS_ACCESS_KEY_ID"] = "any"
os.environ["AWS_SECRET_ACCESS_KEY"] = "any"
os.environ["CUDA_VISIBLE_DEVICES"] = "all"
os.environ["RAY_ADDRESS"] = "auto"

# Check GPU
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")

# Run training with the unified script
print("🎯 Starting Stage 1 training...")
result = subprocess.run([
    sys.executable, "train.py",
    "--mode", "local",  # Run local mode within the Ray job
    "--config", "configs/stage1_minimal.yaml",
    "--steps", "100",  # Start with 100 steps for testing
    "--debug"
])

print(f"✅ Training completed with exit code: {result.returncode}")
EOF'

# Submit as Ray job
echo "🎯 Submitting Ray job..."
kubectl exec sedd-ray-cluster-head -n ray-cluster -- ray job submit \
    --runtime-env-json '{
        "pip": [
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "datasets>=2.14.0",
            "mlflow",
            "einops",
            "accelerate",
            "pyyaml"
        ],
        "env_vars": {
            "CUDA_VISIBLE_DEVICES": "all",
            "PYTHONPATH": "/home/ray"
        }
    }' \
    -- python /tmp/run_stage1.py

# Cleanup
rm -rf $TEMP_DIR

echo "✅ Job submitted! Monitor progress:"
echo "   kubectl exec sedd-ray-cluster-head -n ray-cluster -- ray job list"
echo "   kubectl exec sedd-ray-cluster-head -n ray-cluster -- ray job logs <job-id>"
