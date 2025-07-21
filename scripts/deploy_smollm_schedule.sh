#!/bin/bash
# Deploy Stage 1 training with SmolLM3 multi-stage schedule and ByteDance merging

set -e

echo "🚀 Stage 1 SEDD Training with SmolLM3 Schedule"
echo "============================================="
echo "📚 Following SmolLM3's proven 3-stage training approach"
echo "🔀 With ByteDance model merging for efficiency"
echo ""

# Configuration
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENVIRONMENT="${1:-cluster}"
CONFIG_TEMPLATE="configs/stage1_smollm_schedule.yaml.j2"

echo "📁 Project root: $PROJECT_ROOT"
echo "🌐 Environment: $ENVIRONMENT"
echo "📄 Template: $CONFIG_TEMPLATE"
echo ""
echo "Training Schedule:"
echo "  Stage 1: Foundation (100B tokens, 85% web, 12% code, 3% math)"
echo "  Stage 2: Refinement (50B tokens, 75% web, 15% code, 10% math)"
echo "  Stage 3: Specialization (20B tokens, 63% web, 24% code, 13% reasoning)"
echo ""

# Step 1: Test configuration locally
echo "🎨 Step 1: Testing SmolLM3 schedule configuration..."
cd "$PROJECT_ROOT"

# Test template rendering
python3 train.py --mode=local --config="$CONFIG_TEMPLATE" --environment="$ENVIRONMENT" --steps=1 --debug 2>&1 | grep -E "(Rendered|Stage|tokens)" || true

# Step 2: Create deployment package
echo ""
echo "📦 Step 2: Creating deployment package..."
TEMP_DIR=$(mktemp -d)
PACKAGE_DIR="$TEMP_DIR/diffusion_model"
mkdir -p "$PACKAGE_DIR"

# Copy all necessary files
cp -r "$PROJECT_ROOT/src" "$PACKAGE_DIR/"
cp -r "$PROJECT_ROOT/configs" "$PACKAGE_DIR/"
cp "$PROJECT_ROOT/train.py" "$PACKAGE_DIR/"

# Enhanced requirements with SmolLM3 dependencies
cat > "$PACKAGE_DIR/requirements.txt" << EOF
torch>=2.0.0
transformers>=4.30.0
datasets>=2.14.0
numpy
tqdm
mlflow
einops
accelerate
pyyaml
jinja2
tensorboard
wandb
sentencepiece  # For multilingual tokenization
bitsandbytes  # For 8-bit optimization
EOF

# Create SmolLM3-aware launcher
cat > "$PACKAGE_DIR/launch_smollm_training.py" << 'EOF'
#!/usr/bin/env python3
"""Launch SmolLM3-style multi-stage training"""

import os
import subprocess
import sys
import torch
from datetime import datetime

print("🚀 SmolLM3 Multi-Stage Training Launcher")
print("=" * 60)

# Environment setup
os.environ["CUDA_VISIBLE_DEVICES"] = "all"
os.environ["MLFLOW_TRACKING_URI"] = "http://<gpu-host>:30500"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30333"
os.environ["AWS_ACCESS_KEY_ID"] = "any"
os.environ["AWS_SECRET_ACCESS_KEY"] = "any"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KUBERNETES_SERVICE_HOST"] = "true"

# Check environment
print("🔍 Environment Check")
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name} ({props.total_memory / 1e9:.2f} GB)")

# Change to project directory
os.chdir("/home/ray/diffusion_model")

# Launch training with SmolLM3 schedule
print("\n📊 Training Schedule:")
print("  Stage 1: Foundation - 100B tokens")
print("  Stage 2: Refinement - 50B tokens")
print("  Stage 3: Specialization - 20B tokens")
print("  Total: 170B tokens with progressive data quality")
print("\n🔀 ByteDance Model Merging:")
print("  Constant LR periods for checkpoint merging")
print("  EMA-based stability with automatic recovery")

cmd = [
    sys.executable, "train.py",
    "--mode", "ray",
    "--config", "configs/stage1_smollm_schedule.yaml.j2",
    "--environment", "cluster",
    "--ray-address", "auto"
]

print(f"\n🎯 Command: {' '.join(cmd)}")
result = subprocess.run(cmd)

if result.returncode == 0:
    print("\n✅ SmolLM3 multi-stage training completed successfully!")
else:
    print(f"\n❌ Training failed with exit code: {result.returncode}")
    sys.exit(result.returncode)
EOF
chmod +x "$PACKAGE_DIR/launch_smollm_training.py"

# Create deployment info
cat > "$PACKAGE_DIR/DEPLOYMENT_INFO.txt" << EOF
SmolLM3 Multi-Stage Training Deployment
======================================
Deployed: $(date)
Git commit: $(cd "$PROJECT_ROOT" && git rev-parse --short HEAD 2>/dev/null || echo "unknown")
Configuration: configs/stage1_smollm_schedule.yaml.j2
Target: Ray cluster GPU workers

Training Stages:
1. Foundation (100B tokens) - Diverse web, code, math data
2. Refinement (50B tokens) - Higher quality data mixture
3. Specialization (20B tokens) - Task-specific synthetic data

Features:
- SmolLM3 data mixture proportions
- Progressive context extension (2K → 4K → 8K)
- ByteDance model merging with constant LR
- Grouped Query Attention (GQA)
- EMA-based training stability
EOF

# Package it
cd "$TEMP_DIR"
tar -czf diffusion_model.tar.gz diffusion_model/
PACKAGE_SIZE=$(ls -lh diffusion_model.tar.gz | awk '{print $5}')
echo "✅ Package created: diffusion_model.tar.gz ($PACKAGE_SIZE)"

# Step 3: Deploy to cluster
echo ""
echo "📤 Step 3: Uploading to Ray cluster..."
kubectl cp diffusion_model.tar.gz "ray-cluster/sedd-ray-cluster-head:/tmp/"

# Setup cluster environment
kubectl exec sedd-ray-cluster-head -n ray-cluster -- bash -c "
    cd /home/ray
    rm -rf diffusion_model
    tar -xzf /tmp/diffusion_model.tar.gz
    cd diffusion_model
    pip install -r requirements.txt --quiet
    echo '✅ Environment prepared for SmolLM3 training'
"

# Step 4: Create Ray job with proper resources
echo ""
echo "🎯 Step 4: Creating SmolLM3 training job..."
cat > "$TEMP_DIR/smollm_training_job.yaml" << EOF
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: smollm3-schedule-$(date +%Y%m%d-%H%M%S)
  namespace: ray-cluster
  labels:
    app: sedd-training
    stage: "1"
    schedule: "smollm3"
    merging: "bytedance"
spec:
  clusterSelector:
    ray.io/cluster: sedd-ray-cluster

  runtimeEnvYAML: |
    env_vars:
      CUDA_VISIBLE_DEVICES: "all"
      MLFLOW_TRACKING_URI: "http://<gpu-host>:30500"
      MLFLOW_S3_ENDPOINT_URL: "http://<gpu-host>:30333"
      AWS_ACCESS_KEY_ID: "any"
      AWS_SECRET_ACCESS_KEY: "any"
      PYTHONPATH: "/home/ray/diffusion_model"
      RAY_ADDRESS: "auto"
      TOKENIZERS_PARALLELISM: "false"
      KUBERNETES_SERVICE_HOST: "true"
      # SmolLM3 specific
      TRAINING_SCHEDULE: "smollm3"
      MODEL_MERGING: "bytedance"
      STAGE_CHECKPOINTS: "true"

  entrypoint: "cd /home/ray/diffusion_model && python launch_smollm_training.py"

  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: 7200  # Keep logs for 2 hours

  submitterPodTemplate:
    spec:
      restartPolicy: Never
      containers:
      - name: ray-job-submitter
        image: rayproject/ray:2.47.1-py311-gpu
        resources:
          requests:
            cpu: 4
            memory: 8Gi
          limits:
            cpu: 8
            memory: 16Gi
EOF

kubectl apply -f "$TEMP_DIR/smollm_training_job.yaml"

# Get job name
JOB_NAME=$(kubectl get rayjob -n ray-cluster --sort-by=.metadata.creationTimestamp -o name | tail -1 | cut -d'/' -f2)

echo ""
echo "========================================="
echo "✅ SmolLM3 Schedule Deployment Complete!"
echo "========================================="
echo ""
echo "📊 Training Configuration:"
echo "   - Total tokens: 170B (100B + 50B + 20B)"
echo "   - Data sources: SmolLM3 exact mixture"
echo "   - Context extension: 2K → 4K → 8K"
echo "   - Model merging: ByteDance constant LR"
echo "   - Memory optimization: Grouped Query Attention"
echo ""
echo "🔀 Key Features:"
echo "   - 3-stage progressive training"
echo "   - Automatic checkpoint merging"
echo "   - EMA-based stability recovery"
echo "   - Stage-specific metrics tracking"
echo ""
echo "📈 Monitor your training:"
echo "   - Ray Dashboard: http://<gpu-host>:31011"
echo "   - MLflow: http://<gpu-host>:30500"
echo "   - Grafana: http://<gpu-host>:30301"
echo ""
echo "📝 Useful commands:"
echo "   kubectl get rayjob $JOB_NAME -n ray-cluster"
echo "   kubectl logs -l job-name=$JOB_NAME -n ray-cluster -f"
echo "   kubectl exec sedd-ray-cluster-head -n ray-cluster -- ray job list"
echo ""
echo "🎯 Expected Timeline:"
echo "   - Stage 1: ~40 hours (100B tokens)"
echo "   - Stage 2: ~20 hours (50B tokens)"
echo "   - Stage 3: ~8 hours (20B tokens)"
echo "   - Total: ~68 hours for full training"
echo ""

# Cleanup
rm -rf "$TEMP_DIR"

echo "🚀 SmolLM3 multi-stage training is starting!"
