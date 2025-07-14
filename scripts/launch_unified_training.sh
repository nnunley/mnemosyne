#!/bin/bash
# Launch Unified SEDD Training on Kubernetes Cluster
# This script prepares data and starts distributed training

set -e

echo "🚀 Launching Unified SEDD Training"
echo "=================================="

# Configuration
KUBECONFIG="$HOME/.kube/k3s-workstation-config"
RAY_ADDRESS="ray://<gpu-host>:30001"
MLFLOW_URI="http://<gpu-host>:30500"
GRAFANA_URL="http://<gpu-host>:30030"

export KUBECONFIG=$KUBECONFIG

# Step 1: Check cluster status
echo "📊 Step 1: Checking cluster status..."
kubectl get nodes
echo ""

# Check Ray cluster
echo "🔍 Checking Ray cluster..."
kubectl get pods -n default | grep ray || echo "Ray cluster not found"
echo ""

# Check monitoring services
echo "📈 Checking monitoring services..."
kubectl get svc -n mlflow | grep mlflow || echo "MLflow not found"
kubectl get svc -n monitoring | grep grafana || echo "Grafana not found"
echo ""

# Step 2: Prepare data
echo "📚 Step 2: Preparing unified dataset..."
python3 << EOF
import sys
sys.path.append('.')

print("Creating unified dataset with code, conversations, and text...")

from src.data.unified_dataset import UnifiedSEDDDataset
from transformers import GPT2TokenizerFast

# Initialize tokenizer
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# Create dataset
dataset = UnifiedSEDDDataset(
    tokenizer=tokenizer,
    max_length=512,
    data_types=["code", "conversation", "text"],
    data_ratios={
        "code": 0.4,
        "conversation": 0.4,
        "text": 0.2
    }
)

# Save dataset
dataset.save_dataset("data/unified_sedd_dataset.json")

# Print statistics
stats = dataset.get_data_statistics()
print("\nDataset Statistics:")
for key, value in stats.items():
    print(f"  {key}: {value}")
EOF

# Step 3: Create Kubernetes Job
echo ""
echo "🏗️ Step 3: Creating Kubernetes training job..."

cat > k8s/unified-training-job.yaml << 'EOF'
apiVersion: batch/v1
kind: Job
metadata:
  name: sedd-unified-training-$(date +%Y%m%d-%H%M%S)
  namespace: default
  labels:
    app: sedd-training
    phase: unified
spec:
  template:
    spec:
      restartPolicy: OnFailure
      containers:
      - name: sedd-trainer
        image: rayproject/ray-ml:2.9.0-py310-gpu
        command: ["/bin/bash", "-c"]
        args:
        - |
          # Install dependencies
          pip install transformers datasets tokenizers tqdm pyyaml mlflow tensorboard

          # Clone repo or mount code
          git clone https://github.com/yourusername/diffusion_model.git /workspace || true
          cd /workspace

          # Copy local code if available
          cp -r /code/* . || true

          # Run unified training
          python train_unified_sedd.py \
            --ray-address=$RAY_ADDRESS \
            --mlflow-uri=$MLFLOW_TRACKING_URI \
            --num-workers=2 \
            --use-gpu
        env:
        - name: RAY_ADDRESS
          value: "ray://mnemosyne-ray-cluster-head-svc:10001"
        - name: MLFLOW_TRACKING_URI
          value: "http://mlflow-server.mlflow:5000"
        - name: PYTHONUNBUFFERED
          value: "1"
        resources:
          requests:
            memory: "16Gi"
            cpu: "4"
            nvidia.com/gpu: "1"
          limits:
            memory: "32Gi"
            cpu: "8"
            nvidia.com/gpu: "1"
        volumeMounts:
        - name: code
          mountPath: /code
        - name: data
          mountPath: /data
      volumes:
      - name: code
        hostPath:
          path: /home/user/development/diffusion_model
          type: Directory
      - name: data
        hostPath:
          path: /home/user/development/diffusion_model/data
          type: Directory
EOF

# Step 4: Submit Ray job directly
echo ""
echo "🎯 Step 4: Submitting training job to Ray cluster..."

python3 << 'EOF'
import ray
from ray.job_submission import JobSubmissionClient
import os

# Ray cluster address
ray_address = "http://<gpu-host>:30265"

print(f"Connecting to Ray cluster at {ray_address}...")

# Create job submission client
client = JobSubmissionClient(ray_address)

# Training script
training_script = """
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

print("Starting Unified SEDD Training on Ray Cluster")
print("=" * 50)

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Import and run training
import sys
sys.path.append('.')

from train_unified_sedd import main
main()
"""

# Runtime environment
runtime_env = {
    "working_dir": ".",
    "pip": [
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0",
        "tokenizers",
        "tqdm",
        "pyyaml",
        "mlflow",
        "tensorboard"
    ],
    "env_vars": {
        "MLFLOW_TRACKING_URI": "http://<gpu-host>:30500",
        "CUDA_VISIBLE_DEVICES": "0",
    }
}

# Submit job
print("Submitting job...")
job_id = client.submit_job(
    entrypoint=f"python -c '{training_script}'",
    runtime_env=runtime_env,
    metadata={"name": "sedd-unified-training"}
)

print(f"\n✅ Job submitted successfully!")
print(f"Job ID: {job_id}")
print(f"Monitor at: {ray_address}/#/jobs/{job_id}")
EOF

# Step 5: Show monitoring URLs
echo ""
echo "🎉 Training launched! Monitor your training at:"
echo "================================================"
echo ""
echo "📊 Ray Dashboard:  http://<gpu-host>:30265"
echo "📈 MLflow:         http://<gpu-host>:30500"
echo "📉 Grafana:        http://<gpu-host>:30030 (admin/admin_secret)"
echo "🔍 Prometheus:     http://<gpu-host>:30090"
echo ""
echo "📝 Useful commands:"
echo "  Watch pods:      kubectl get pods -w"
echo "  Ray logs:        kubectl logs -f <ray-pod-name>"
echo "  Port forward:    kubectl port-forward svc/mlflow-external -n mlflow 5000:5000"
echo ""
echo "🚀 Happy training!"
