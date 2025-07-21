#!/bin/bash

# deploy_optimized_training.sh - Deploy optimized training job with pip cache

set -euo pipefail

# Configuration
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
KUBECONFIG="${KUBECONFIG:-$HOME/.kube/k3s-workstation-config}"
NAMESPACE="ray-cluster"

echo "🚀 Deploying Optimized Git-Based Training Job"
echo "📅 Timestamp: $TIMESTAMP"
echo "🔧 Using kubeconfig: $KUBECONFIG"

# Render template with timestamp
sed "s/{{ timestamp }}/$TIMESTAMP/g" k8s/optimized-git-training.yaml > k8s/optimized-git-training-rendered.yaml

echo "📝 Generated job manifest: k8s/optimized-git-training-rendered.yaml"

# Apply the job
kubectl --kubeconfig="$KUBECONFIG" apply -f k8s/optimized-git-training-rendered.yaml

JOB_NAME="optimized-git-training-$TIMESTAMP"
echo "✅ Job deployed: $JOB_NAME"

# Show status
echo ""
echo "📊 Job Status:"
kubectl --kubeconfig="$KUBECONFIG" get job "$JOB_NAME" -n "$NAMESPACE"

echo ""
echo "🔍 Monitoring commands:"
echo "  Status: kubectl --kubeconfig=$KUBECONFIG get job $JOB_NAME -n $NAMESPACE"
echo "  Logs:   kubectl --kubeconfig=$KUBECONFIG logs job/$JOB_NAME -n $NAMESPACE -f"
echo "  Delete: kubectl --kubeconfig=$KUBECONFIG delete job $JOB_NAME -n $NAMESPACE"

echo ""
echo "💾 Pip cache benefits:"
echo "  - First run: Downloads ~2.5GB of dependencies"
echo "  - Subsequent runs: Uses /fast/pip-cache for instant startup"
echo "  - Cache location: /fast/pip-cache on cluster storage"

echo ""
echo "🎯 Training features:"
echo "  - 3-stage training: Foundation → Refinement → Specialization"
echo "  - Progressive context: 1K → 2K → 4K tokens"
echo "  - Performance monitoring with tokens/sec metrics"
echo "  - Ray cluster integration with resource monitoring"
echo "  - Checkpoints saved to /fast/checkpoints/"

echo "✅ Deployment complete!"
