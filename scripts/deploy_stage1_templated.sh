#!/bin/bash
# Deploy Stage 1 training using Jinja templates
# This script shows how the template system works

set -e

echo "🚀 Stage 1 SEDD Training with Template System"
echo "============================================="

# Configuration
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENVIRONMENT="${1:-cluster}"  # Default to cluster environment
CONFIG_TEMPLATE="configs/stage1_minimal.yaml.j2"

echo "📁 Project root: $PROJECT_ROOT"
echo "🌐 Environment: $ENVIRONMENT"
echo "📄 Template: $CONFIG_TEMPLATE"

# Step 1: Test template rendering locally
echo ""
echo "🎨 Step 1: Testing template rendering locally..."
cd "$PROJECT_ROOT"

# Render the template locally to verify
python3 -c "
from pathlib import Path
from jinja2 import Template
import os
from datetime import datetime

# Load template
with open('$CONFIG_TEMPLATE', 'r') as f:
    template = Template(f.read())

# Render with cluster settings
context = {
    'timestamp': datetime.now().isoformat(),
    'environment': '$ENVIRONMENT',
    'experiment_name': 'stage1_sedd_$ENVIRONMENT',
    'ray_address': 'ray://<gpu-host>:31010',
    'dataset_name': 'smollm',  # Prioritizing SmolLM
    'max_samples': 1000000,
    'use_gpu': True,
    'num_workers': 2,
    'batch_size': 8,
    'max_steps': 50000,
    'mlflow_uri': 'http://<gpu-host>:30500',
    's3_endpoint': 'http://<gpu-host>:30333',
    's3_bucket': 'sedd-checkpoints',
    'checkpoint_dir': 's3://sedd-checkpoints/stage1',
}

rendered = template.render(**context)
print('✅ Template rendered successfully!')
print('📄 First 10 lines:')
print('\\n'.join(rendered.split('\\n')[:10]))
"

# Step 2: Create deployment package with templates
echo ""
echo "📦 Step 2: Creating deployment package with templates..."
TEMP_DIR=$(mktemp -d)
PACKAGE_DIR="$TEMP_DIR/diffusion_model"
mkdir -p "$PACKAGE_DIR"

# Copy source and configs
cp -r "$PROJECT_ROOT/src" "$PACKAGE_DIR/"
cp -r "$PROJECT_ROOT/configs" "$PACKAGE_DIR/"
cp "$PROJECT_ROOT/train.py" "$PACKAGE_DIR/"

# Ensure Jinja2 is in requirements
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
EOF

# Create deployment script that uses templates
cat > "$PACKAGE_DIR/launch_with_template.py" << 'EOF'
#!/usr/bin/env python3
"""Launch Stage 1 training with template-based configuration"""

import os
import subprocess
import sys
from datetime import datetime

print("🚀 Stage 1 Training Launcher with Templates")
print("=" * 60)

# Environment check
print("🔍 Environment Check")
print(f"Python: {sys.version}")
print(f"Working directory: {os.getcwd()}")

# Set environment variables for template rendering
os.environ["KUBERNETES_SERVICE_HOST"] = "true"  # Mark as cluster environment
os.environ["RAY_ADDRESS"] = "auto"
os.environ["MLFLOW_TRACKING_URI"] = "http://<gpu-host>:30500"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://<gpu-host>:30333"
os.environ["S3_BUCKET"] = "sedd-checkpoints"
os.environ["CHECKPOINT_DIR"] = "s3://sedd-checkpoints/stage1"

# Change to project directory
os.chdir("/home/ray/diffusion_model")

# Run training with template
print("\n🎯 Launching training with template configuration...")
cmd = [
    sys.executable, "train.py",
    "--mode", "ray",
    "--config", "configs/stage1_minimal.yaml.j2",  # Use template directly
    "--environment", "cluster",
    "--steps", "50000",
    "--ray-address", "auto"
]

print(f"Command: {' '.join(cmd)}")
result = subprocess.run(cmd)

if result.returncode == 0:
    print("\n✅ Training completed successfully!")
else:
    print(f"\n❌ Training failed with exit code: {result.returncode}")
    sys.exit(result.returncode)
EOF
chmod +x "$PACKAGE_DIR/launch_with_template.py"

# Create package
cd "$TEMP_DIR"
tar -czf diffusion_model.tar.gz diffusion_model/
echo "✅ Package created with templates"

# Step 3: Deploy to cluster
echo ""
echo "📤 Step 3: Deploying to Ray cluster..."
kubectl cp diffusion_model.tar.gz "ray-cluster/sedd-ray-cluster-head:/tmp/"

# Extract and setup
kubectl exec sedd-ray-cluster-head -n ray-cluster -- bash -c "
    cd /home/ray
    rm -rf diffusion_model
    tar -xzf /tmp/diffusion_model.tar.gz
    cd diffusion_model
    pip install -r requirements.txt --quiet
    echo '✅ Environment prepared with template support'
"

# Step 4: Create Ray job
echo ""
echo "🎯 Step 4: Creating Ray job..."
cat > "$TEMP_DIR/stage1_template_job.yaml" << EOF
apiVersion: ray.io/v1
kind: RayJob
metadata:
  name: stage1-template-$(date +%Y%m%d-%H%M%S)
  namespace: ray-cluster
  labels:
    app: sedd-training
    stage: "1"
    config: template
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

  entrypoint: "cd /home/ray/diffusion_model && python launch_with_template.py"

  shutdownAfterJobFinishes: true
  ttlSecondsAfterFinished: 3600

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
EOF

kubectl apply -f "$TEMP_DIR/stage1_template_job.yaml"

# Get job name
JOB_NAME=$(kubectl get rayjob -n ray-cluster --sort-by=.metadata.creationTimestamp -o name | tail -1 | cut -d'/' -f2)

echo ""
echo "========================================="
echo "✅ Template-Based Deployment Complete!"
echo "========================================="
echo ""
echo "🎨 Key Features:"
echo "   - Jinja2 templates for dynamic configuration"
echo "   - Environment-aware settings (dev/staging/prod/cluster)"
echo "   - Automatic S3 bucket configuration"
echo "   - SmolLM dataset prioritized over Exercism"
echo ""
echo "📊 Monitor your training:"
echo "   - Ray Dashboard: http://<gpu-host>:31011"
echo "   - MLflow: http://<gpu-host>:30500"
echo ""
echo "📝 Check job status:"
echo "   kubectl get rayjob $JOB_NAME -n ray-cluster"
echo "   kubectl logs -l job-name=$JOB_NAME -n ray-cluster -f"
echo ""
echo "🎯 Configuration:"
echo "   - Template: configs/stage1_minimal.yaml.j2"
echo "   - Environment: $ENVIRONMENT"
echo "   - Dataset: SmolLM (prioritized)"
echo "   - Steps: 50,000"
echo ""

# Cleanup
rm -rf "$TEMP_DIR"

echo "🚀 Stage 1 training with templates is starting!"
