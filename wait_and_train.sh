#!/usr/bin/env bash
# Wait for dependencies and run training

export KUBECONFIG=~/.kube/microk8s-config

echo "⏳ Waiting for PyTorch installation to complete..."
echo "This may take 5-10 minutes for the first installation."
echo ""

# Function to check if torch is installed
check_torch() {
    kubectl exec -n ray-cluster deployment/ray-head -- python -c 'import torch; print("PyTorch", torch.__version__)' 2>/dev/null
}

# Wait for torch installation
COUNTER=0
while ! check_torch; do
    COUNTER=$((COUNTER+1))
    echo -ne "\r⏳ Waiting... ($((COUNTER*10)) seconds elapsed)"
    sleep 10

    # Show pip progress every 30 seconds
    if [ $((COUNTER % 3)) -eq 0 ]; then
        echo ""
        echo "📦 Installation progress:"
        kubectl exec -n ray-cluster deployment/ray-head -- sh -c 'ls -la /home/ray/anaconda3/lib/python3.8/site-packages/ | grep -E "(torch|transformers)" | tail -5' 2>/dev/null || echo "Still downloading..."
    fi
done

echo ""
echo "✅ PyTorch installed!"

# Copy files
RAY_HEAD_POD=$(kubectl get pods -n ray-cluster -l app=ray-head -o jsonpath='{.items[0].metadata.name}')
echo "📦 Copying training files to pod: $RAY_HEAD_POD"

kubectl cp train_on_ray.py ray-cluster/$RAY_HEAD_POD:/tmp/train_on_ray.py
kubectl cp .env ray-cluster/$RAY_HEAD_POD:/tmp/.env

# Run training
echo ""
echo "🚀 Starting training on Ray cluster..."
echo "===================================="

kubectl exec -n ray-cluster deployment/ray-head -- python /tmp/train_on_ray.py

echo ""
echo "📊 To view Ray dashboard: http://<gpu-host>:30265"
echo "🔍 To monitor GPUs: ssh <user>@<gpu-host> 'watch nvidia-smi'"
