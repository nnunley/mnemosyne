#!/bin/bash
set -e

# Deploy Ray Cluster to Kubernetes
# This script deploys Ray as part of the SEDD infrastructure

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

# Deploy KubeRay operator first
echo "📦 Step 1: Deploying KubeRay operator..."
$SCRIPT_DIR/deploy-ray-operator.sh

# Deploy Ray cluster
echo ""
echo "📦 Step 2: Deploying Ray cluster..."
cd "$PROJECT_ROOT"

# Delete existing cluster if present
kubectl delete -k kustomize/base/ray-only/ --ignore-not-found=true

# Apply the Ray cluster configuration
kubectl apply -k kustomize/base/ray-only/

echo "⏳ Waiting for Ray head to be ready..."
kubectl wait --namespace=ray-cluster \
    --for=condition=ready \
    --timeout=300s \
    pod -l ray.io/node-type=head

echo "⏳ Waiting for Ray workers..."
# Give workers time to start
sleep 10

# Check Ray cluster status
echo ""
echo "📊 Ray Cluster Status:"
kubectl get pods -n ray-cluster
echo ""

# Show service endpoints
echo "🌐 Ray Services:"
kubectl get services -n ray-cluster
echo ""

# Get external access info
RAY_DASHBOARD_PORT=$(kubectl get service sedd-ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="dashboard")].nodePort}' 2>/dev/null || echo "30265")
RAY_CLIENT_PORT=$(kubectl get service sedd-ray-head-service -n ray-cluster -o jsonpath='{.spec.ports[?(@.name=="client")].nodePort}' 2>/dev/null || echo "30001")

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
import time

try:
    print('Attempting to connect to Ray...')
    ray.init('ray://$NODE_IP:$RAY_CLIENT_PORT')
    print('✅ Ray connection successful!')
    print(f'   Resources: {ray.cluster_resources()}')
    ray.shutdown()
except Exception as e:
    print(f'❌ Ray connection failed: {e}')
    print('This is normal if the cluster is still starting up.')
    print('Wait a minute and try: ray.init(\"ray://$NODE_IP:$RAY_CLIENT_PORT\")')
"

echo ""
echo "🎉 Ray cluster deployment complete!"
echo ""
echo "Next steps:"
echo "1. Test connection: ray.init('ray://$NODE_IP:$RAY_CLIENT_PORT')"
echo "2. Monitor at: http://$NODE_IP:$RAY_DASHBOARD_PORT"
echo "3. Submit jobs with: ray job submit --address ray://$NODE_IP:$RAY_CLIENT_PORT"
