#!/bin/bash
# Deploy SmolLM3 Stage 1 training with multi-GPU support

set -e

echo "=================================="
echo "SmolLM3 Stage 1 Multi-GPU Training"
echo "=================================="

# Export KUBECONFIG
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check if dataset cache exists
echo "Checking dataset cache..."
kubectl exec -n ray-cluster -it $(kubectl get pods -n ray-cluster -l app=dataset-cache -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || echo "none") -- ls -la /fast/dataset-cache/smollm3-stage1 2>/dev/null || {
    echo "⚠️  Dataset cache not found. Deploying cache job first..."
    kubectl apply -f k8s/smollm3-dataset-cache-job.yaml
    echo "Waiting for dataset caching to complete (this may take 10-15 minutes)..."
    kubectl wait --for=condition=complete --timeout=30m job/smollm3-dataset-cache -n ray-cluster || {
        echo "❌ Dataset caching failed or timed out!"
        kubectl logs -n ray-cluster job/smollm3-dataset-cache --tail=50
        exit 1
    }
}

# Deploy scaled Ray cluster with 2 GPU workers
echo ""
echo "Deploying Ray cluster with 2 GPU workers..."
kubectl apply -f k8s/raycluster-scaled.yaml

# Wait for Ray cluster to be ready
echo "Waiting for Ray cluster to be ready..."
sleep 30  # Initial wait for pods to be created

# Check Ray head pod
kubectl wait --for=condition=ready --timeout=5m pod -n ray-cluster -l ray.io/node-type=head,ray.io/cluster=sedd-ray-training-scaled

# Check Ray worker pods (should be 2)
echo "Waiting for 2 GPU worker pods..."
for i in {1..60}; do
    WORKER_COUNT=$(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-training-scaled --no-headers 2>/dev/null | wc -l)
    if [ "$WORKER_COUNT" -eq "2" ]; then
        echo "✅ Found 2 GPU worker pods"
        break
    fi
    echo "Waiting for GPU workers... ($WORKER_COUNT/2 ready)"
    sleep 5
done

# Verify GPU availability
echo ""
echo "Verifying GPU availability..."
kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-training-scaled -o jsonpath='{.items[0].metadata.name}') -- nvidia-smi -L || {
    echo "⚠️  GPU verification failed on worker 1"
}

kubectl exec -n ray-cluster $(kubectl get pods -n ray-cluster -l ray.io/node-type=worker,ray.io/cluster=sedd-ray-training-scaled -o jsonpath='{.items[1].metadata.name}') -- nvidia-smi -L || {
    echo "⚠️  GPU verification failed on worker 2"
}

# Deploy multi-GPU training job
echo ""
echo "Deploying SmolLM3 Stage 1 multi-GPU training job..."
kubectl apply -f k8s/smollm3-stage1-multi-gpu.yaml

# Get job name
JOB_NAME="smollm3-stage1-multi-gpu"

# Wait for job pod to be created
echo "Waiting for training job pod..."
sleep 10

# Get pod name
POD_NAME=$(kubectl get pods -n ray-cluster -l job-name=$JOB_NAME -o jsonpath='{.items[0].metadata.name}')

if [ -z "$POD_NAME" ]; then
    echo "❌ Training pod not found!"
    exit 1
fi

echo ""
echo "=================================="
echo "✅ Multi-GPU Training Deployed!"
echo "=================================="
echo ""
echo "Training pod: $POD_NAME"
echo ""
echo "Monitor with:"
echo "  kubectl logs -n ray-cluster $POD_NAME -f"
echo ""
echo "Ray dashboard:"
echo "  http://<gpu-host>:31266"
echo ""
echo "MLflow UI:"
echo "  http://<gpu-host>:30500"
echo ""
echo "GPU usage:"
echo "  kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=worker -o name | head -1) -- nvidia-smi"
echo ""
echo "=================================="
