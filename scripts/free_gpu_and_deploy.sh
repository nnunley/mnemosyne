#!/bin/bash
# Free GPU and Deploy 10-Stage Experiment
# ========================================

echo "🚀 Freeing GPU and deploying 10-stage experiment"
echo "================================================"

# Delete any pending jobs
echo "🧹 Cleaning up failed jobs..."
kubectl delete job single-10stage-experiment -n ray-cluster 2>/dev/null || true
kubectl delete job single-10stage-minimal -n ray-cluster 2>/dev/null || true

# Check what's using the GPU
echo -e "\n📊 Current GPU usage:"
kubectl get pods -n ray-cluster -o custom-columns=NAME:.metadata.name,CPU:.spec.containers[*].resources.requests.cpu,GPU:.spec.containers[*].resources.requests."nvidia\.com/gpu",STATUS:.status.phase

# Scale down Ray GPU workers
echo -e "\n🔧 Scaling down Ray GPU workers..."
kubectl scale deployment sedd-ray-cluster-worker-gpu-workers --replicas=0 -n ray-cluster 2>/dev/null || \
kubectl patch raycluster sedd-ray-cluster -n ray-cluster --type='json' -p='[{"op": "replace", "path": "/spec/workerGroupSpecs/0/replicas", "value": 0}]' 2>/dev/null || \
echo "Could not scale workers - they may already be scaled down"

# Wait for GPU to be freed
echo -e "\n⏳ Waiting for GPU to be freed..."
sleep 10

# Check if GPU worker is gone
if kubectl get pod sedd-ray-cluster-worker-gpu-workers-lptj8 -n ray-cluster 2>/dev/null; then
    echo "Waiting for worker pod to terminate..."
    kubectl wait --for=delete pod/sedd-ray-cluster-worker-gpu-workers-lptj8 -n ray-cluster --timeout=30s || true
fi

# Show current resources
echo -e "\n📈 Current resource allocation:"
kubectl describe nodes | grep -A 5 "Allocated resources" | grep -E "cpu|gpu"

# Deploy the experiment
echo -e "\n🚀 Deploying 10-stage experiment..."
kubectl apply -f k8s/single-10stage-experiment.yaml

# Wait and check status
sleep 5
POD_NAME=$(kubectl get pods -n ray-cluster -l app=single-10stage-experiment -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)

if [ -n "$POD_NAME" ]; then
    echo -e "\n✅ Pod created: $POD_NAME"
    kubectl get pod $POD_NAME -n ray-cluster -o wide
    
    # Wait for pod to start
    echo -e "\n⏳ Waiting for pod to start..."
    kubectl wait --for=condition=Ready pod/$POD_NAME -n ray-cluster --timeout=60s || true
    
    # Follow logs
    echo -e "\n📜 Following logs..."
    kubectl logs -f $POD_NAME -n ray-cluster
else
    echo -e "\n❌ Pod not created. Checking events..."
    kubectl describe job single-10stage-experiment -n ray-cluster | tail -20
fi