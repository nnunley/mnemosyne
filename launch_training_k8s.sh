#!/bin/bash
set -e

echo "🚀 Launching SEDD Training on Kubernetes"
echo "========================================"

# Set kubeconfig
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check cluster connectivity
echo "✅ Checking cluster connection..."
kubectl get nodes

# Create the training job
cat <<EOF | kubectl apply -f -
apiVersion: batch/v1
kind: Job
metadata:
  name: sedd-training-$(date +%Y%m%d-%H%M%S)
  namespace: default
spec:
  template:
    metadata:
      labels:
        app: sedd-training
    spec:
      containers:
      - name: trainer
        image: nvcr.io/nvidia/pytorch:23.10-py3
        command: ["/bin/bash", "-c"]
        args:
        - |
          set -e
          echo "🚀 SEDD Training Starting..."

          # Install dependencies
          echo "📦 Installing dependencies..."
          pip install transformers datasets mlflow scipy pyyaml tqdm

          # Create training script inline
          cat > /tmp/train.py << 'SCRIPT'
          import os
          import torch
          import logging
          from datetime import datetime

          logging.basicConfig(level=logging.INFO)
          logger = logging.getLogger(__name__)

          # Log environment
          logger.info(f"CUDA available: {torch.cuda.is_available()}")
          logger.info(f"CUDA devices: {torch.cuda.device_count()}")
          if torch.cuda.is_available():
              for i in range(torch.cuda.device_count()):
                  logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")

          # Set up MLflow if available
          mlflow_uri = os.getenv('MLFLOW_TRACKING_URI')
          if mlflow_uri:
              try:
                  import mlflow
                  mlflow.set_tracking_uri(mlflow_uri)
                  logger.info(f"MLflow tracking at: {mlflow_uri}")
              except Exception as e:
                  logger.warning(f"Could not connect to MLflow: {e}")

          # Simple training loop
          logger.info("Starting training...")
          device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

          # Create a simple model
          from transformers import GPT2LMHeadModel, GPT2Config
          config = GPT2Config(
              vocab_size=50257,
              n_positions=512,
              n_embd=768,
              n_layer=12,
              n_head=12,
          )
          model = GPT2LMHeadModel(config).to(device)
          logger.info(f"Model created with {sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")

          # Training loop
          optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

          for step in range(100):
              # Dummy data
              input_ids = torch.randint(0, 50257, (4, 128)).to(device)

              outputs = model(input_ids=input_ids, labels=input_ids)
              loss = outputs.loss

              loss.backward()
              optimizer.step()
              optimizer.zero_grad()

              if step % 10 == 0:
                  logger.info(f"Step {step}: loss={loss.item():.4f}")

          logger.info("Training complete!")
          SCRIPT

          # Run training
          python /tmp/train.py

        env:
        # MLflow tracking (if available)
        - name: MLFLOW_TRACKING_URI
          value: "http://mlflow-server.mlflow.svc.cluster.local:5000"

        # Experiment tracking
        - name: MLFLOW_EXPERIMENT_NAME
          value: "sedd_k8s_test"

        # GPU configuration
        - name: CUDA_VISIBLE_DEVICES
          value: "0,1"

        # Python settings
        - name: PYTHONUNBUFFERED
          value: "1"

        resources:
          requests:
            memory: "16Gi"
            cpu: "4"
            nvidia.com/gpu: 2
          limits:
            memory: "32Gi"
            cpu: "8"
            nvidia.com/gpu: 2

      restartPolicy: OnFailure
  backoffLimit: 1
EOF

echo ""
echo "📋 Job created! Monitoring..."
echo ""

# Get the job name
JOB_NAME=$(kubectl get jobs -n default --selector=app=sedd-training --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')

echo "Job name: $JOB_NAME"
echo ""

# Wait for pod to be created
echo "⏳ Waiting for pod to be created..."
sleep 5

# Get pod name
POD_NAME=$(kubectl get pods -n default --selector=job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}')

if [ -z "$POD_NAME" ]; then
    echo "❌ Pod not found yet. Run 'kubectl get pods' to check status"
else
    echo "Pod name: $POD_NAME"
    echo ""
    echo "📊 Following logs..."
    echo "================================"
    kubectl logs -f $POD_NAME -n default || true
fi

echo ""
echo "💡 Useful commands:"
echo "  kubectl get pods                    # Check pod status"
echo "  kubectl logs $POD_NAME              # View logs"
echo "  kubectl describe pod $POD_NAME      # Get details"
echo "  kubectl delete job $JOB_NAME        # Clean up"
