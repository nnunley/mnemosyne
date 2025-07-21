#!/bin/bash
# Deploy ByteDance PMA training job with fixes

set -e

# Get timestamp for unique job name
TIMESTAMP=$(date +%Y%m%d-%H%M%S)

echo "🚀 Deploying ByteDance PMA training job (fixed version)..."
echo "📅 Timestamp: $TIMESTAMP"

# First, let's check if we need to copy source code to /fast
if [ ! -d "/fast/diffusion_model/src" ]; then
    echo "⚠️  Source code not found in /fast/diffusion_model"
    echo "📦 Consider copying source code to /fast/diffusion_model for full implementation"
    echo "   The job will use a minimal placeholder implementation"
fi

# Render the template
RENDERED_FILE="k8s/bytedance-pma-training-rendered-${TIMESTAMP}.yaml"
sed "s/{{ timestamp }}/${TIMESTAMP}/g" k8s/bytedance-pma-training-fixed.yaml > "$RENDERED_FILE"

echo "📝 Rendered job manifest: $RENDERED_FILE"

# Apply the job
echo "🚀 Applying job to cluster..."
kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config apply -f "$RENDERED_FILE"

echo "✅ Job deployed: bytedance-pma-training-${TIMESTAMP}"
echo ""
echo "📊 Monitor with:"
echo "  kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config logs -f job/bytedance-pma-training-${TIMESTAMP} -n ray-cluster"
echo ""
echo "🔍 Check status with:"
echo "  kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config get job bytedance-pma-training-${TIMESTAMP} -n ray-cluster"
echo ""
echo "🗑️  Clean up with:"
echo "  kubectl --kubeconfig=/home/user/.kube/k3s-workstation-config delete job bytedance-pma-training-${TIMESTAMP} -n ray-cluster"
