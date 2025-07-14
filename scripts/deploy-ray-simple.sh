#!/bin/bash
set -e

# Simple Ray Cluster deployment without Kustomize complications

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🚀 Deploying Ray Cluster to Kubernetes (Simple)"
echo "============================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check if kubectl is working
if ! kubectl get nodes >/dev/null 2>&1; then
    echo "❌ Error: Cannot connect to Kubernetes cluster"
    echo "Make sure k3s is running and KUBECONFIG is set correctly"
    exit 1
fi

echo "✅ Connected to Kubernetes cluster"

# Create namespace if it doesn't exist
echo "📁 Creating ray-cluster namespace..."
kubectl create namespace ray-cluster --dry-run=client -o yaml | kubectl apply -f -

# Apply configurations directly
echo "📦 Deploying Ray components..."
cd "$PROJECT_ROOT/kustomize/base"

# Apply configs in order
kubectl apply -f configmap-env.yaml -n ray-cluster
kubectl apply -f redis-deployment.yaml -n ray-cluster
kubectl apply -f redis-service.yaml -n ray-cluster
kubectl apply -f ray-cluster-simple.yaml -n ray-cluster

echo "⏳ Waiting for deployments to be ready..."
kubectl wait --namespace=ray-cluster \
    --for=condition=available \
    --timeout=300s \
    deployment/ray-head

kubectl wait --namespace=ray-cluster \
    --for=condition=available \
    --timeout=300s \
    deployment/ray-worker-gpu

# Check Ray cluster status
echo "📊 Ray Cluster Status:"
kubectl get pods -n ray-cluster
echo ""

# Show service endpoints
echo "🌐 Ray Services:"
kubectl get services -n ray-cluster
echo ""

# Get external access info
RAY_DASHBOARD_PORT=$(kubectl get service ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="dashboard")].nodePort}')
RAY_CLIENT_PORT=$(kubectl get service ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="client")].nodePort}')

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
    print('   This is normal if Ray is still starting up.')
    print('   Wait a minute and try connecting manually.')
"

echo ""
echo "🎉 Ray cluster deployment complete!"
echo ""
echo "Next steps:"
echo "1. Connect to Ray: ray://$NODE_IP:$RAY_CLIENT_PORT"
echo "2. Monitor at: http://$NODE_IP:$RAY_DASHBOARD_PORT"
echo "3. Launch training with one of the training scripts"
