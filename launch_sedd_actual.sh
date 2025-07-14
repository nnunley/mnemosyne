#!/bin/bash
set -e

echo "🚀 Launching Actual SEDD Training on Kubernetes"
echo "============================================="

export KUBECONFIG=~/.kube/k3s-workstation-config

# Create ConfigMap with training code
kubectl apply -f - <<'EOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: sedd-training-code
  namespace: default
data:
  train_simple.py: |
    #!/usr/bin/env python3
    """Simple SEDD training for K8s deployment"""

    import os
    import sys
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from datetime import datetime
    import logging

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    def main():
        logger.info("=== SEDD Training Started ===")

        # Check GPU availability
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Device: {device}")

        if torch.cuda.is_available():
            logger.info(f"GPU Count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                logger.info(f"GPU {i}: {props.name}")
                logger.info(f"  Memory: {props.total_memory / 1e9:.1f} GB")
                logger.info(f"  Compute Capability: {props.major}.{props.minor}")

        # Simple SEDD-inspired model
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

        # Initialize model
        logger.info("Creating model...")
        model = SimpleSEDD().to(device)
        param_count = sum(p.numel() for p in model.parameters()) / 1e6
        logger.info(f"Model parameters: {param_count:.1f}M")

        # Training setup
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        logger.info("Starting training loop...")
        for step in range(100):
            # Generate dummy data
            batch_size = 4
            seq_len = 128
            input_ids = torch.randint(0, 50257, (batch_size, seq_len)).to(device)
            targets = torch.randint(0, 50257, (batch_size, seq_len)).to(device)

            # Forward pass
            logits = model(input_ids)
            loss = criterion(logits.view(-1, 50257), targets.view(-1))

            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # Log progress
            if step % 10 == 0:
                logger.info(f"Step {step:4d} | Loss: {loss.item():.4f}")

                # GPU memory stats
                if torch.cuda.is_available():
                    allocated = torch.cuda.memory_allocated(device) / 1e9
                    reserved = torch.cuda.memory_reserved(device) / 1e9
                    logger.info(f"  GPU Memory: {allocated:.1f}GB allocated, {reserved:.1f}GB reserved")

        logger.info("Training completed successfully!")

        # Save a checkpoint
        checkpoint_path = "/tmp/sedd_checkpoint.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'step': 100,
        }, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")

    if __name__ == "__main__":
        main()
EOF

# Create the training job
kubectl apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: sedd-actual-$(date +%Y%m%d-%H%M%S)
  namespace: default
spec:
  template:
    metadata:
      labels:
        app: sedd-actual-training
    spec:
      containers:
      - name: trainer
        image: pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
        command: ["python", "/code/train_simple.py"]
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        - name: PYTHONUNBUFFERED
          value: "1"
        - name: TORCH_CUDA_ARCH_LIST
          value: "7.0;7.5;8.0;8.6"

        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1
          limits:
            memory: "16Gi"
            cpu: "8"
            nvidia.com/gpu: 1

        volumeMounts:
        - name: training-code
          mountPath: /code
        - name: dshm
          mountPath: /dev/shm

      volumes:
      - name: training-code
        configMap:
          name: sedd-training-code
          defaultMode: 0755
      - name: dshm
        emptyDir:
          medium: Memory
          sizeLimit: 8Gi

      restartPolicy: OnFailure
  backoffLimit: 2
EOF

echo ""
echo "✅ Job created! Monitoring..."

# Get the job name
JOB_NAME=$(kubectl get jobs -n default --selector=app=sedd-actual-training --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1:].metadata.name}')
echo "Job: $JOB_NAME"

# Wait for pod
sleep 5
POD_NAME=$(kubectl get pods -n default --selector=job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}')
echo "Pod: $POD_NAME"

echo ""
echo "📊 Status:"
kubectl get pod $POD_NAME -n default

echo ""
echo "💡 Commands:"
echo "  kubectl logs -f $POD_NAME -n default"
echo "  kubectl exec -it $POD_NAME -n default -- nvidia-smi"
