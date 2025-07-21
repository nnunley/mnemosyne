#!/bin/bash

# sync_source_to_cluster.sh - Sync source code to cluster for ByteDance training

set -euo pipefail

KUBECONFIG="${KUBECONFIG:-$HOME/.kube/k3s-workstation-config}"
NAMESPACE="ray-cluster"

echo "🔄 Syncing source code to cluster..."

# Create a temporary pod to copy files
cat << 'EOF' | kubectl --kubeconfig="$KUBECONFIG" apply -f -
apiVersion: v1
kind: Pod
metadata:
  name: source-sync-pod
  namespace: ray-cluster
spec:
  containers:
  - name: sync
    image: busybox
    command: ['sleep', '3600']
    volumeMounts:
    - name: fast-storage
      mountPath: /fast
  volumes:
  - name: fast-storage
    hostPath:
      path: /fast
      type: DirectoryOrCreate
  nodeSelector:
    kubernetes.io/hostname: ndn-master
EOF

echo "⏳ Waiting for sync pod to be ready..."
kubectl --kubeconfig="$KUBECONFIG" wait --for=condition=ready pod/source-sync-pod -n "$NAMESPACE" --timeout=60s

echo "📦 Creating directory structure..."
kubectl --kubeconfig="$KUBECONFIG" exec source-sync-pod -n "$NAMESPACE" -- mkdir -p /fast/diffusion_model/src

echo "📤 Copying source files..."
# Copy src directory
kubectl --kubeconfig="$KUBECONFIG" cp src source-sync-pod:/fast/diffusion_model/src -n "$NAMESPACE"

# Copy configs
kubectl --kubeconfig="$KUBECONFIG" cp configs source-sync-pod:/fast/diffusion_model/ -n "$NAMESPACE"

# Copy specific files needed
for file in train.py setup.py requirements.txt; do
  if [ -f "$file" ]; then
    kubectl --kubeconfig="$KUBECONFIG" cp "$file" source-sync-pod:/fast/diffusion_model/ -n "$NAMESPACE"
  fi
done

echo "🗑️ Cleaning up sync pod..."
kubectl --kubeconfig="$KUBECONFIG" delete pod source-sync-pod -n "$NAMESPACE" --grace-period=0 --force

echo "✅ Source code synced to /fast/diffusion_model/ on cluster!"
