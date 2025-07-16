#!/bin/bash
set -e

# Deploy Ray Cluster to Kubernetes
# This script deploys Ray as part of the Titans infrastructure

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🚀 Deploying Ray Cluster to Kubernetes"
echo "=================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check if kubectl is working
if ! kubectl get nodes >/dev/null 2>&1; then
    echo "❌ Error: Cannot connect to Kubernetes cluster"
    echo "Make sure k3s is running and KUBECONFIG is set correctly"
    exit 1
fi

echo "✅ Connected to Kubernetes cluster"

# Deploy storage first (required for Ray package cache)
echo "📦 Deploying Ray package cache storage..."
kubectl apply -f k8s/ray-package-cache.yaml

# Create directory on host for local storage
echo "📁 Creating package cache directory on host..."
ssh <user>@<gpu-host> "sudo mkdir -p /opt/ray-packages && sudo chmod 755 /opt/ray-packages"

# Deploy Ray cluster
echo "📦 Deploying Ray cluster with optimized GPU allocation..."
kubectl apply -f k8s/raycluster-gpu.yaml

echo "⏳ Waiting for Ray cluster to be ready..."
kubectl wait --namespace=ray-cluster \
    --for=condition=ready \
    --timeout=300s \
    raycluster/sedd-ray-cluster

echo "⏳ Checking worker group status..."
kubectl get pods -n ray-cluster -l ray.io/cluster=sedd-ray-cluster

# Check Ray cluster status
echo "📊 Ray Cluster Status:"
kubectl get pods -n ray-cluster
echo ""

# Show service endpoints
echo "🌐 Ray Services:"
kubectl get services -n ray-cluster
echo ""

# Get external access info
RAY_DASHBOARD_PORT=$(kubectl get service sedd-ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="dashboard")].nodePort}')
RAY_CLIENT_PORT=$(kubectl get service sedd-ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="client")].nodePort}')

NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "🎯 Ray Cluster Access:"
echo "  Dashboard: http://$NODE_IP:$RAY_DASHBOARD_PORT"
echo "  Client:    ray://$NODE_IP:$RAY_CLIENT_PORT"
echo ""

# Test connectivity
echo "🔍 Testing Ray connectivity..."
python3 -c "
import ray
import sys

try:
    ray.init('ray://$NODE_IP:$RAY_CLIENT_PORT')
    print('✅ Ray connection successful!')
    print(f'   Resources: {ray.cluster_resources()}')
    ray.shutdown()
except Exception as e:
    print(f'❌ Ray connection failed: {e}')
    sys.exit(1)
"

echo ""
echo "🎉 Ray cluster deployment complete!"
echo ""
echo "Next steps:"
echo "1. Update your Titans config to use: ray://$NODE_IP:$RAY_CLIENT_PORT"
echo "2. Run: python scripts/setup_networking.py"
echo "3. Monitor at: http://$NODE_IP:$RAY_DASHBOARD_PORT"
