#!/usr/bin/env bash
# Check Ray cluster deployment status

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"
export KUBECONFIG

echo "🔍 Ray Cluster Deployment Status"
echo "================================"
echo ""

# Check namespace
echo "📁 Namespace:"
kubectl get ns ray-cluster -o wide 2>/dev/null || echo "Namespace not found"
echo ""

# Check pods
echo "🚀 Pods:"
kubectl get pods -n ray-cluster -o wide
echo ""

# Check services
echo "🌐 Services:"
kubectl get svc -n ray-cluster
echo ""

# Check jobs
echo "💼 Jobs:"
kubectl get jobs -n ray-cluster
echo ""

# Check Ray installation status
echo "📦 Ray Installation Status:"
RAY_HEAD_POD=$(kubectl get pods -n ray-cluster -l app=ray-head -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [[ -n "$RAY_HEAD_POD" ]]; then
    kubectl exec -n ray-cluster $RAY_HEAD_POD -- python -c "import ray; print('✅ Ray is installed')" 2>/dev/null || echo "⏳ Ray installation in progress..."
fi
echo ""

# Check if PyTorch is installed
echo "🔥 PyTorch Installation Status:"
if [[ -n "$RAY_HEAD_POD" ]]; then
    kubectl exec -n ray-cluster $RAY_HEAD_POD -- python -c "import torch; print(f'✅ PyTorch {torch.__version__} installed')" 2>/dev/null || echo "⏳ PyTorch installation in progress..."
fi
echo ""

# Check training job status
echo "📊 Training Job Status:"
TRAINING_POD=$(kubectl get pods -n ray-cluster -l job-name=training-with-metrics -o jsonpath='{.items[0].metadata.name}' 2>/dev/null)
if [[ -n "$TRAINING_POD" ]]; then
    kubectl logs -n ray-cluster $TRAINING_POD --tail=5 2>/dev/null | tail -5
else
    echo "No training job running"
fi
echo ""

# Show access points
echo "🎯 Access Points:"
echo "  - Ray Dashboard: ${RAY_DASHBOARD_URL}"
echo "  - Ray Client: ${RAY_CLIENT_URL}"
echo "  - MinIO Storage: http://${MINIO_ENDPOINT}"
echo "  - Redis Cache: ${REDIS_ENDPOINT}"
echo ""

# Show next steps
echo "📋 Next Steps:"
if kubectl exec -n ray-cluster $RAY_HEAD_POD -- python -c "import ray" 2>/dev/null; then
    echo "  ✅ Ray is ready! Training can begin."
    echo "  - Monitor training: kubectl logs -n ray-cluster job/training-with-metrics -f"
    echo "  - Check metrics: kubectl exec -n ray-cluster <pod> -- cat /tmp/training_metrics.json"
else
    echo "  ⏳ Waiting for Ray installation to complete..."
    echo "  - Check installation progress: kubectl logs -n ray-cluster deployment/sedd-ray-head --tail=20"
fi
