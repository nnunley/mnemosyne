#!/bin/bash
set -e

# Cleanup Ray Cluster from Kubernetes
echo "🧹 Cleaning up Ray Cluster from Kubernetes"
echo "==========================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/microk8s-config

# Delete the Ray cluster namespace and all resources
echo "🗑️  Deleting Ray cluster resources..."
kubectl delete namespace ray-cluster --ignore-not-found=true

# Wait for cleanup
echo "⏳ Waiting for cleanup to complete..."
kubectl wait --for=delete namespace/ray-cluster --timeout=60s || true

echo "✅ Ray cluster cleanup complete!"
echo ""
echo "To redeploy: ./scripts/deploy-ray-cluster.sh"
