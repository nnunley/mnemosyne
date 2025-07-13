#!/bin/bash
set -e

# Deploy Shared Infrastructure for All LLM Projects
# This creates common services used by Titans, Ezra Climate, and future projects

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "🚀 Deploying Shared LLM Infrastructure"
echo "====================================="

# Set Kubernetes context
export KUBECONFIG=~/.kube/microk8s-config

# Check if kubectl is working
if ! kubectl get nodes >/dev/null 2>&1; then
    echo "❌ Error: Cannot connect to Kubernetes cluster"
    echo "Make sure MicroK8s is running and KUBECONFIG is set correctly"
    exit 1
fi

echo "✅ Connected to Kubernetes cluster"

# Deploy shared MLflow server
echo "📊 Deploying shared MLflow server..."
kubectl apply -f "$PROJECT_ROOT/kustomize/base/shared-mlflow.yaml"

echo "⏳ Waiting for MLflow to be ready..."
kubectl wait --namespace=shared-services \
    --for=condition=available \
    --timeout=300s \
    deployment/mlflow-server

# Get MLflow access info
MLFLOW_PORT=$(kubectl get service mlflow-service -n shared-services -o jsonpath='{.spec.ports[0].nodePort}')
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

echo "📊 MLflow Server Status:"
kubectl get pods -n shared-services
echo ""

echo "🌐 MLflow Access:"
echo "  Web UI: http://$NODE_IP:$MLFLOW_PORT"
echo "  Tracking URI: http://$NODE_IP:$MLFLOW_PORT"
echo ""

# Test MLflow connectivity
echo "🔍 Testing MLflow connectivity..."
python3 -c "
import requests
import sys

try:
    response = requests.get('http://$NODE_IP:$MLFLOW_PORT/health', timeout=10)
    if response.status_code == 200:
        print('✅ MLflow server is healthy!')
    else:
        print(f'⚠️  MLflow returned status: {response.status_code}')
except Exception as e:
    print(f'❌ MLflow connection failed: {e}')
    sys.exit(1)
"

echo ""
echo "🎉 Shared infrastructure deployment complete!"
echo ""
echo "Available services:"
echo "- MLflow: http://$NODE_IP:$MLFLOW_PORT"
echo "- Cross-namespace access: shared-mlflow.default.svc.cluster.local:5000"
echo ""
echo "Usage in projects:"
echo "- Titans: Uses auto-discovery via network manager"
echo "- Ezra Climate: Configure MLflow URI to http://$NODE_IP:$MLFLOW_PORT"
echo "- Future projects: Use shared-services namespace"
