#!/bin/bash
set -e

echo "🚀 Launching Minimal SEDD Training on Kubernetes"
echo "=============================================="

# Set kubeconfig
export KUBECONFIG=~/.kube/k3s-workstation-config

# Create the training job with minimal resources
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: sedd-minimal-$(date +%Y%m%d-%H%M%S)
  namespace: default
spec:
  template:
    metadata:
      labels:
        app: sedd-training-minimal
    spec:
      containers:
      - name: trainer
        image: pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
        command: ["python", "-c"]
        args:
        - |
          import os
          import torch
          import logging
          from datetime import datetime

          logging.basicConfig(level=logging.INFO)
          logger = logging.getLogger(__name__)

          # Log environment
          logger.info(f"Starting SEDD Minimal Training")
          logger.info(f"CUDA available: {torch.cuda.is_available()}")
          logger.info(f"CUDA devices: {torch.cuda.device_count()}")

          if torch.cuda.is_available():
              for i in range(torch.cuda.device_count()):
                  logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
                  logger.info(f"GPU {i} Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")

          # Use first GPU only
          device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
          logger.info(f"Using device: {device}")

          # Test GPU with simple operation
          if torch.cuda.is_available():
              x = torch.randn(1000, 1000).to(device)
              y = torch.randn(1000, 1000).to(device)
              z = torch.matmul(x, y)
              logger.info(f"GPU test successful: {z.shape}")

          logger.info("Training would start here...")
          logger.info("Job completed successfully!")

        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        - name: PYTHONUNBUFFERED
          value: "1"

        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
            nvidia.com/gpu: 1
          limits:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1

      restartPolicy: OnFailure
  backoffLimit: 1
EOF

echo ""
echo "📋 Job created! Waiting for pod..."

# Wait a moment
sleep 3

# Get the job name
JOB_NAME=$(kubectl get jobs -n default --selector=app=sedd-training-minimal --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
echo "Job: $JOB_NAME"

# Get pod name
POD_NAME=$(kubectl get pods -n default --selector=job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [ -z "$POD_NAME" ]; then
    echo "Waiting for pod creation..."
    sleep 5
    POD_NAME=$(kubectl get pods -n default --selector=job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}')
fi

echo "Pod: $POD_NAME"
echo ""

# Check pod status
kubectl get pod $POD_NAME -n default

echo ""
echo "📊 Following logs..."
echo "=================="
kubectl logs -f $POD_NAME -n default 2>/dev/null || echo "Waiting for pod to start..."

echo ""
echo "💡 Commands:"
echo "  kubectl get pods -n default"
echo "  kubectl logs $POD_NAME -n default"
echo "  kubectl describe pod $POD_NAME -n default"
