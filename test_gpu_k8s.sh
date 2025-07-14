#!/bin/bash
set -e

echo "🧪 Testing GPU Access on Kubernetes"
echo "==================================="

export KUBECONFIG=~/.kube/k3s-workstation-config

# Create a simple GPU test
kubectl run gpu-test-$(date +%s) --rm -it --restart=Never \
  --image=nvidia/cuda:11.7.1-base-ubuntu22.04 \
  --limits="nvidia.com/gpu=1" \
  -- nvidia-smi
