#!/bin/bash
# Deploy GPU-enabled Ray cluster for SEDD training

set -e

echo "🚀 Deploying GPU-enabled Ray cluster..."

# Set the correct kubeconfig
export KUBECONFIG=~/.kube/k3s-workstation-config

# Check if we can connect to the cluster
echo "📡 Checking cluster connectivity..."
kubectl get nodes || {
    echo "❌ Failed to connect to cluster. Make sure KUBECONFIG is set correctly."
    exit 1
}

# Check if GPU nodes are available
echo "🎮 Checking GPU availability..."
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu | grep -v "<none>" || {
    echo "⚠️  Warning: No GPU nodes found. The GPU workers may not schedule properly."
}

# Delete any existing Ray clusters to avoid conflicts
echo "🧹 Cleaning up existing Ray clusters..."
kubectl delete raycluster --all -n ray-cluster --ignore-not-found=true

# Wait for cleanup
echo "⏳ Waiting for cleanup to complete..."
sleep 10

# Apply the GPU-enabled Ray cluster
echo "📦 Deploying GPU-enabled Ray cluster..."
kubectl apply -k k8s/kustomize/base/raycluster

# Wait for the head pod to be ready
echo "⏳ Waiting for Ray head pod to be ready..."
kubectl wait --for=condition=ready pod -l ray.io/node-type=head -n ray-cluster --timeout=300s || {
    echo "❌ Ray head pod failed to become ready"
    kubectl describe pods -l ray.io/node-type=head -n ray-cluster
    exit 1
}

# Check dependency installation
echo "📦 Checking dependency installation..."
kubectl logs -l ray.io/node-type=head -n ray-cluster -c install-deps --tail=20

# Get Ray cluster status
echo "📊 Ray cluster status:"
kubectl get raycluster -n ray-cluster
kubectl get pods -n ray-cluster -o wide

# Display connection information
echo ""
echo "✅ GPU-enabled Ray cluster deployed successfully!"
echo ""
echo "🔗 Connection information:"
echo "   Ray Client: ray://<gpu-host>:31010"
echo "   Ray Dashboard: http://<gpu-host>:31011"
echo ""
echo "🧪 Test the cluster with:"
echo "   ray job submit --address http://<gpu-host>:31010 -- python -c 'import ray; ray.init(); print(ray.available_resources())'"
echo ""
echo "🎮 GPU test command:"
echo "   ray job submit --address http://<gpu-host>:31010 -- python -c 'import torch; print(f\"CUDA available: {torch.cuda.is_available()}\"); print(f\"GPU count: {torch.cuda.device_count()}\")'"
