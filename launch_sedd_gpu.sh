#!/bin/bash
set -e

echo "🚀 Launching SEDD Training with GPU Support"
echo "=========================================="

export KUBECONFIG=~/.kube/k3s-workstation-config

# Create the training job with nvidia runtime
kubectl apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: sedd-gpu-$(date +%Y%m%d-%H%M%S)
  namespace: default
spec:
  template:
    metadata:
      labels:
        app: sedd-gpu-training
    spec:
      runtimeClassName: nvidia  # Use nvidia runtime for GPU access
      containers:
      - name: trainer
        image: pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
        command: ["python", "-c"]
        args:
        - |
          import os
          import torch
          import torch.nn as nn
          import torch.optim as optim
          import logging
          from datetime import datetime

          logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
          logger = logging.getLogger(__name__)

          logger.info("=== SEDD GPU Training Started ===")

          # Check GPU
          device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
          logger.info(f"Device: {device}")
          logger.info(f"CUDA available: {torch.cuda.is_available()}")

          if torch.cuda.is_available():
              logger.info(f"GPU Count: {torch.cuda.device_count()}")
              for i in range(torch.cuda.device_count()):
                  props = torch.cuda.get_device_properties(i)
                  logger.info(f"GPU {i}: {props.name}")
                  logger.info(f"  Memory: {props.total_memory / 1e9:.1f} GB")
                  logger.info(f"  Compute: {props.major}.{props.minor}")

          # Create model
          class SimpleSEDD(nn.Module):
              def __init__(self, vocab_size=50257, hidden_dim=768):
                  super().__init__()
                  self.embed = nn.Embedding(vocab_size, hidden_dim)
                  self.layers = nn.ModuleList([
                      nn.TransformerEncoderLayer(hidden_dim, 12, dim_feedforward=3072)
                      for _ in range(12)
                  ])
                  self.output = nn.Linear(hidden_dim, vocab_size)

              def forward(self, x):
                  x = self.embed(x)
                  for layer in self.layers:
                      x = layer(x)
                  return self.output(x)

          logger.info("Creating model...")
          model = SimpleSEDD().to(device)
          param_count = sum(p.numel() for p in model.parameters()) / 1e6
          logger.info(f"Model parameters: {param_count:.1f}M")

          # Training
          optimizer = optim.AdamW(model.parameters(), lr=1e-4)
          criterion = nn.CrossEntropyLoss()

          logger.info("Starting training on GPU...")
          for step in range(100):
              # Dummy data
              input_ids = torch.randint(0, 50257, (8, 256)).to(device)
              targets = torch.randint(0, 50257, (8, 256)).to(device)

              logits = model(input_ids)
              loss = criterion(logits.view(-1, 50257), targets.view(-1))

              loss.backward()
              optimizer.step()
              optimizer.zero_grad()

              if step % 10 == 0:
                  logger.info(f"Step {step:4d} | Loss: {loss.item():.4f}")
                  if torch.cuda.is_available():
                      allocated = torch.cuda.memory_allocated(device) / 1e9
                      reserved = torch.cuda.memory_reserved(device) / 1e9
                      logger.info(f"  GPU Memory: {allocated:.1f}GB used, {reserved:.1f}GB reserved")

          logger.info("Training completed successfully on GPU!")

        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        - name: PYTHONUNBUFFERED
          value: "1"
        - name: TORCH_CUDA_ARCH_LIST
          value: "7.0;7.5;8.0;8.6;8.9"

        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1
          limits:
            memory: "16Gi"
            cpu: "8"
            nvidia.com/gpu: 1

      restartPolicy: OnFailure
  backoffLimit: 2
EOF

echo ""
echo "✅ Job created! Monitoring..."

# Get job and pod info
JOB_NAME=$(kubectl get jobs -n default --selector=app=sedd-gpu-training --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
echo "Job: $JOB_NAME"

sleep 5
POD_NAME=$(kubectl get pods -n default --selector=job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}')
echo "Pod: $POD_NAME"

echo ""
echo "📊 Following logs..."
kubectl logs -f $POD_NAME -n default || echo "Waiting for pod to start..."
