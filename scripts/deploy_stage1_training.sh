#!/bin/bash
# Comprehensive Stage 1 training deployment script for Ray cluster
# This script packages the entire project and deploys it properly

set -e  # Exit on error

echo "========================================="
echo "🚀 Stage 1 SEDD Training Deployment"
echo "========================================="

# Configuration
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLUSTER_NAMESPACE="ray-cluster"
RAY_HEAD_POD="sedd-ray-cluster-head"
REMOTE_PROJECT_DIR="/home/ray/diffusion_model"

echo "📁 Project root: $PROJECT_ROOT"

# Step 1: Create a clean package of the project
echo ""
echo "📦 Step 1: Creating project package..."
TEMP_DIR=$(mktemp -d)
PACKAGE_DIR="$TEMP_DIR/diffusion_model"
mkdir -p "$PACKAGE_DIR"

# Copy all necessary files
echo "   Copying source code..."
cp -r "$PROJECT_ROOT/src" "$PACKAGE_DIR/"
cp -r "$PROJECT_ROOT/configs" "$PACKAGE_DIR/"
cp "$PROJECT_ROOT/train.py" "$PACKAGE_DIR/"
cp "$PROJECT_ROOT/CLAUDE.md" "$PACKAGE_DIR/" 2>/dev/null || true

# Copy data if available
if [ -d "$PROJECT_ROOT/data/exercism_cache" ]; then
    echo "   Copying cached data..."
    mkdir -p "$PACKAGE_DIR/data"
    cp -r "$PROJECT_ROOT/data/exercism_cache" "$PACKAGE_DIR/data/"
fi

# Create requirements file
echo "   Creating requirements.txt..."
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
tensorboard
wandb
EOF

# Create the deployment info
echo "   Creating deployment info..."
cat > "$PACKAGE_DIR/DEPLOYMENT_INFO.txt" << EOF
Stage 1 SEDD Training Deployment
================================
Deployed: $(date)
Git commit: $(cd "$PROJECT_ROOT" && git rev-parse --short HEAD 2>/dev/null || echo "unknown")
Configuration: configs/stage1_minimal.yaml
Target: Ray cluster GPU workers
EOF

# Create tarball
cd "$TEMP_DIR"
tar -czf diffusion_model.tar.gz diffusion_model/
PACKAGE_SIZE=$(ls -lh diffusion_model.tar.gz | awk '{print $5}')
echo "✅ Package created: diffusion_model.tar.gz ($PACKAGE_SIZE)"

# Step 2: Upload to Ray cluster
echo ""
echo "📤 Step 2: Uploading to Ray cluster..."
kubectl cp diffusion_model.tar.gz "$CLUSTER_NAMESPACE/$RAY_HEAD_POD:/tmp/diffusion_model.tar.gz"
echo "✅ Upload complete"

# Step 3: Prepare the cluster environment
echo ""
echo "🔧 Step 3: Preparing cluster environment..."
kubectl exec "$RAY_HEAD_POD" -n "$CLUSTER_NAMESPACE" -- bash -c "
    echo '   Cleaning previous deployment...'
    rm -rf $REMOTE_PROJECT_DIR
    mkdir -p $REMOTE_PROJECT_DIR
    
    echo '   Extracting package...'
    cd /home/ray
    tar -xzf /tmp/diffusion_model.tar.gz
    
    echo '   Setting permissions...'
    chmod -R 755 $REMOTE_PROJECT_DIR
    
    echo '   Installing dependencies...'
    cd $REMOTE_PROJECT_DIR
    pip install -r requirements.txt --quiet
    
    echo '✅ Environment prepared'
"

# Step 4: Create the training launcher script
echo ""
echo "📝 Step 4: Creating training launcher..."
kubectl exec "$RAY_HEAD_POD" -n "$CLUSTER_NAMESPACE" -- bash -c "cat > $REMOTE_PROJECT_DIR/launch_training.py << 'EOF'
#!/usr/bin/env python3
'''Stage 1 SEDD Training Launcher for Ray Cluster'''

import os
import sys
import subprocess
import torch
import ray
from datetime import datetime

def check_environment():
    '''Check GPU and environment setup'''
    print('🔍 Environment Check')
    print('=' * 60)
    print(f'Python: {sys.version}')
    print(f'PyTorch: {torch.__version__}')
    print(f'Ray: {ray.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    print(f'GPU count: {torch.cuda.device_count()}')
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f'GPU {i}: {props.name} ({props.total_memory / 1e9:.2f} GB)')
    
    print(f'Working directory: {os.getcwd()}')
    print(f'Ray address: {os.environ.get(\"RAY_ADDRESS\", \"not set\")}')
    print('=' * 60)

def main():
    '''Main training launcher'''
    print('🚀 Stage 1 SEDD Foundation Training')
    print(f'📅 Started: {datetime.now()}')
    
    # Check environment
    check_environment()
    
    # Set environment variables
    os.environ['MLFLOW_TRACKING_URI'] = 'http://<gpu-host>:30500'
    os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://<gpu-host>:30333'
    os.environ['AWS_ACCESS_KEY_ID'] = 'any'
    os.environ['AWS_SECRET_ACCESS_KEY'] = 'any'
    os.environ['CUDA_VISIBLE_DEVICES'] = 'all'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    
    # Change to project directory
    os.chdir('/home/ray/diffusion_model')
    
    # Run training
    print('\\n🎯 Launching training with Ray distributed mode...')
    cmd = [
        sys.executable, 'train.py',
        '--mode', 'ray',
        '--config', 'configs/stage1_minimal.yaml',
        '--steps', '50000',  # Full 50K steps
        '--ray-address', 'auto'
    ]
    
    print(f'Command: {\" \".join(cmd)}')
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print('\\n✅ Training completed successfully!')
    else:
        print(f'\\n❌ Training failed with exit code: {result.returncode}')
        sys.exit(result.returncode)

if __name__ == '__main__':
    main()
EOF
chmod +x $REMOTE_PROJECT_DIR/launch_training.py
"

# Step 5: Create Ray job submission script
echo ""
echo "🎯 Step 5: Creating Ray job submission..."
cat > "$TEMP_DIR/submit_job.yaml" << EOF
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: stage1-sedd-training-$(date +%Y%m%d-%H%M%S)
  namespace: ray-cluster
  labels:
    app: sedd-training
    stage: "1"
    version: production
spec:
  clusterSelector:
    ray.io/cluster: sedd-ray-cluster
  
  # Runtime environment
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
  
  # The actual training command
  entrypoint: "cd /home/ray/diffusion_model && python launch_training.py"
  
  # Job configuration
  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: 3600  # Keep logs for 1 hour
  
  # Resources for job submission pod
  submitterPodTemplate:
    spec:
      restartPolicy: Never
      containers:
      - name: ray-job-submitter
        image: rayproject/ray:2.47.1-py311-gpu
        resources:
          requests:
            cpu: 2
            memory: 4Gi
          limits:
            cpu: 4
            memory: 8Gi
EOF

# Step 6: Submit the job
echo ""
echo "🚀 Step 6: Submitting Ray job..."
kubectl apply -f "$TEMP_DIR/submit_job.yaml"

# Get job name
JOB_NAME=$(kubectl get rayjob -n ray-cluster --sort-by=.metadata.creationTimestamp -o name | tail -1 | cut -d'/' -f2)

echo ""
echo "========================================="
echo "✅ Deployment Complete!"
echo "========================================="
echo ""
echo "📊 Monitor your training:"
echo "   - Ray Dashboard: http://<gpu-host>:31011"
echo "   - MLflow: http://<gpu-host>:30500"
echo "   - Grafana: http://<gpu-host>:30301"
echo ""
echo "📝 Useful commands:"
echo "   - Check job status:"
echo "     kubectl get rayjob $JOB_NAME -n ray-cluster"
echo ""
echo "   - View job logs:"
echo "     kubectl logs -l job-name=$JOB_NAME -n ray-cluster -f"
echo ""
echo "   - Get Ray job ID and logs:"
echo "     kubectl exec $RAY_HEAD_POD -n ray-cluster -- ray job list"
echo ""
echo "   - SSH to head node:"
echo "     kubectl exec -it $RAY_HEAD_POD -n ray-cluster -- bash"
echo ""
echo "🎯 Training configuration:"
echo "   - Model: SEDD with existing implementation"
echo "   - Dataset: Exercism (26 programming languages)"
echo "   - Steps: 50,000"
echo "   - Batch size: 8 per GPU"
echo "   - GPUs: Auto-detected from cluster"
echo ""

# Cleanup
rm -rf "$TEMP_DIR"

echo "🚀 Stage 1 training is starting on the Ray cluster!"