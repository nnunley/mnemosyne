#!/usr/bin/env bash
# Wait for Ray installation and run training

export KUBECONFIG=~/.kube/microk8s-config

echo "⏳ Waiting for Ray installation to complete..."
echo "This may take 5-10 minutes for the first install."

# Function to check if Ray is ready
check_ray() {
    kubectl exec -n ray-cluster deployment/sedd-ray-head -- python -c "import ray; print('Ray ready!')" 2>/dev/null
}

# Wait for Ray installation
COUNTER=0
while ! check_ray; do
    COUNTER=$((COUNTER+1))
    echo -ne "\r⏳ Waiting for Ray... ($((COUNTER*15)) seconds elapsed)"
    sleep 15

    # Show progress every minute
    if [ $((COUNTER % 4)) -eq 0 ]; then
        echo ""
        echo "📦 Installation progress:"
        kubectl logs -n ray-cluster deployment/sedd-ray-head --tail=3 | tail -3
    fi
done

echo ""
echo "✅ Ray is ready!"

# Test Ray cluster connectivity
echo -e "\n🧪 Testing Ray cluster..."
kubectl exec -n ray-cluster deployment/sedd-ray-head -- ray status

# Run training
echo -e "\n🚀 Running training..."
kubectl exec -n ray-cluster deployment/sedd-ray-head -- python /app/train_simple.py

echo -e "\n✅ Training complete!"
echo "📊 Ray Dashboard: http://<gpu-host>:30265"
echo "🎯 Ray Address: ray://<gpu-host>:30001"
