#!/usr/bin/env bash
# Run training directly on Ray head (skip job dependency installation)

export KUBECONFIG=~/.kube/microk8s-config

echo "🚀 Running training with metrics directly on Ray head"
echo "===================================================="

# Copy training script to Ray head
echo "📄 Copying training script..."
kubectl cp training/train_with_metrics.py ray-cluster/sedd-ray-head-fb9bd6f6f-67dbl:/tmp/train_with_metrics.py

# Run training
echo "🏃 Starting training..."
kubectl exec -n ray-cluster deployment/sedd-ray-head -- python /tmp/train_with_metrics.py

echo "✅ Training complete!"
