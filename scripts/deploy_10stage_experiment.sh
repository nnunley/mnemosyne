#!/bin/bash
# Deploy Single 10-Stage Experiment
# =================================

echo "🚀 Deploying 10-Stage Training Experiment"
echo "=========================================="
echo "Configuration:"
echo "  - Stages: 1-10 (Full suite)"
echo "  - ByteDance PMA: Enabled"
echo "  - Perplexity Threshold: 15%"
echo "  - CPUs: 6"
echo "  - GPU: 1"
echo "=========================================="

# First run cleanup
echo -e "\n🧹 Running cleanup first..."
./scripts/cleanup_ray_resources.sh

echo -e "\n⏳ Waiting for resources to free up..."
sleep 5

# Apply the single experiment
echo -e "\n📦 Deploying experiment..."
kubectl apply -f k8s/single-10stage-experiment.yaml

# Wait for pod to be created
echo -e "\n⏳ Waiting for pod creation..."
sleep 3

# Get pod name
POD_NAME=$(kubectl get pods -n ray-cluster -l app=single-10stage-experiment -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [ -z "$POD_NAME" ]; then
    echo "❌ Pod not created yet. Checking job status..."
    kubectl describe job single-10stage-experiment -n ray-cluster | grep -A 10 Events
else
    echo "✅ Pod created: $POD_NAME"
    
    # Watch pod status
    echo -e "\n📊 Pod status:"
    kubectl get pod $POD_NAME -n ray-cluster -o wide
    
    # Follow logs
    echo -e "\n📜 Following logs (Ctrl+C to stop)..."
    kubectl logs -f $POD_NAME -n ray-cluster
fi