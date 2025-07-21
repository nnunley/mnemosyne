#!/bin/bash
# Clean up failed pods and jobs in ray-cluster namespace

echo "🧹 Cleaning up failed pods and jobs in ray-cluster namespace..."

# Delete failed pods
echo "Deleting Error and ImagePullBackOff pods..."
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config delete pods -n ray-cluster --field-selector=status.phase=Failed 2>/dev/null || true
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config get pods -n ray-cluster -o json | \
  jq -r '.items[] | select(.status.phase == "Pending" or .status.containerStatuses[]?.state.waiting.reason == "ImagePullBackOff" or .status.containerStatuses[]?.state.waiting.reason == "ErrImagePull" or .status.phase == "Failed") | .metadata.name' | \
  xargs -I {} kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config delete pod {} -n ray-cluster --force --grace-period=0 2>/dev/null || true

# Delete completed jobs older than 1 hour
echo "Deleting old completed jobs..."
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config get jobs -n ray-cluster -o json | \
  jq -r '.items[] | select(.status.succeeded == 1) | select(.status.completionTime | . != null and (now - (. | fromdateiso8601)) > 3600) | .metadata.name' | \
  xargs -I {} kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config delete job {} -n ray-cluster 2>/dev/null || true

# Delete failed jobs
echo "Deleting failed jobs..."
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config get jobs -n ray-cluster -o json | \
  jq -r '.items[] | select(.status.failed > 0) | .metadata.name' | \
  xargs -I {} kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config delete job {} -n ray-cluster 2>/dev/null || true

echo "✅ Cleanup complete!"

# Show current state
echo ""
echo "📊 Current pods in ray-cluster namespace:"
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config get pods -n ray-cluster --no-headers | wc -l
kubectl --kubeconfig=$HOME/.kube/k3s-workstation-config get pods -n ray-cluster | grep -E "Running|Pending|ContainerCreating" || echo "No running/pending pods found"
