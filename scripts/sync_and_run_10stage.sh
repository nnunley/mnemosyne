#!/bin/bash
# Sync local code to Ray cluster and run 10-stage training

echo "🔄 Syncing code to Ray cluster..."

# Get Ray head pod name
RAY_HEAD_POD=$(kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config get pods -n ray-cluster -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}')

if [ -z "$RAY_HEAD_POD" ]; then
    echo "❌ Error: Could not find Ray head pod"
    exit 1
fi

echo "📦 Ray head pod: $RAY_HEAD_POD"

# Create directory on Ray head
echo "📁 Creating directory on Ray head..."
kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config exec $RAY_HEAD_POD -n ray-cluster -c ray-head -- mkdir -p /home/ray/diffusion_model_sync

# Copy the training script
echo "📤 Copying training script..."
kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config cp \
    /home/user/development/diffusion_model/scripts/train_clean_end_to_end_stages_1_10.py \
    $RAY_HEAD_POD:/home/ray/diffusion_model_sync/train_10stage.py \
    -n ray-cluster -c ray-head

# Copy necessary source files
echo "📤 Copying source modules..."
kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config exec $RAY_HEAD_POD -n ray-cluster -c ray-head -- mkdir -p /home/ray/diffusion_model_sync/src
kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config exec $RAY_HEAD_POD -n ray-cluster -c ray-head -- mkdir -p /home/ray/diffusion_model_sync/configs

# Copy key source files (you can expand this list as needed)
for file in "src/models/sedd_model.py" "src/models/sedd_enhanced_embeddings.py" "configs/integrated_pipeline.yaml"; do
    if [ -f "/home/user/development/diffusion_model/$file" ]; then
        echo "  - Copying $file"
        kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config cp \
            "/home/user/development/diffusion_model/$file" \
            "$RAY_HEAD_POD:/home/ray/diffusion_model_sync/$file" \
            -n ray-cluster -c ray-head
    fi
done

echo "✅ Code sync complete!"
echo ""
echo "📋 To run the 10-stage training, apply the RayJob:"
echo "   kubectl apply -f k8s/rayjob-10stage-synced.yaml"
