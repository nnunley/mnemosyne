#!/bin/bash
set -e

# Deploy Ray Cluster with KubeRay Operator
# This script installs KubeRay operator and deploys Ray cluster with custom ML image

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🚀 Deploying Ray Cluster with KubeRay Operator"
echo "=============================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check if kubectl is working
if ! kubectl get nodes >/dev/null 2>&1; then
    echo "❌ Error: Cannot connect to Kubernetes cluster"
    echo "Make sure k3s is running and KUBECONFIG is set correctly"
    exit 1
fi

echo "✅ Connected to Kubernetes cluster"

# Step 1: Install KubeRay operator if not present
echo ""
echo "📦 Checking KubeRay operator..."
if kubectl get namespace kuberay-system &> /dev/null; then
    if kubectl get deployment kuberay-operator -n kuberay-system &> /dev/null; then
        echo "✅ KubeRay operator already installed"
    else
        echo "Installing KubeRay operator..."
        kubectl apply -k $PROJECT_ROOT/k8s/kustomize/base/kuberay-operator
    fi
else
    echo "Creating kuberay-system namespace and installing operator..."
    kubectl create namespace kuberay-system
    kubectl apply -k $PROJECT_ROOT/k8s/kustomize/base/kuberay-operator

    echo "⏳ Waiting for KubeRay operator to be ready..."
    kubectl wait --for=condition=available --timeout=300s deployment/kuberay-operator -n kuberay-system
fi

# Step 2: Check if custom image is available
echo ""
echo "🐳 Checking for custom Ray ML image..."
CUSTOM_IMAGE_READY=false

# Check if image exists in local registry or needs to be built
if [ -f "$PROJECT_ROOT/docker/ray-ml/Dockerfile" ]; then
    echo "Found Dockerfile for custom ML image"

    # For now, assume we'll use the official image with runtime pip installs
    # In production, you would build and push the custom image first
    echo "⚠️  Using official Ray image with runtime dependency installation"
    echo "   For production, build custom image with: $PROJECT_ROOT/scripts/build-ray-ml-image.sh"
    CUSTOM_IMAGE_READY=false
fi

# Step 3: Create ray-cluster namespace if needed
if ! kubectl get namespace ray-cluster &> /dev/null; then
    echo ""
    echo "📁 Creating ray-cluster namespace..."
    kubectl create namespace ray-cluster
fi

# Deploy storage first (required for Ray package cache)
echo ""
echo "📦 Deploying Ray package cache storage..."
if [ -f "k8s/ray-package-cache.yaml" ]; then
    kubectl apply -f k8s/ray-package-cache.yaml

    # Create directory on host for local storage
    echo "📁 Creating package cache directory on host..."
    ssh <user>@<gpu-host> "sudo mkdir -p /opt/ray-packages && sudo chmod 755 /opt/ray-packages" || true
fi

# Deploy Ray cluster
echo ""
echo "🚀 Deploying Ray cluster..."

# Use Kustomize if available, otherwise fall back to direct YAML
if [ -d "$PROJECT_ROOT/k8s/kustomize/overlays/production" ] && [ "$CUSTOM_IMAGE_READY" = "true" ]; then
    echo "Using Kustomize with custom image..."
    kubectl apply -k $PROJECT_ROOT/k8s/kustomize/overlays/production
elif [ -f "k8s/raycluster-gpu.yaml" ]; then
    echo "Using existing Ray cluster configuration..."
    kubectl apply -f k8s/raycluster-gpu.yaml
else
    echo "❌ No Ray cluster configuration found!"
    exit 1
fi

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
