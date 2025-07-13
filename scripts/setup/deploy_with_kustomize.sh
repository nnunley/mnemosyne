#!/usr/bin/env bash
# Deploy Ray cluster using Kustomize (built into kubectl)

export KUBECONFIG=~/.kube/microk8s-config

echo "🚀 Deploying Ray Cluster with Kustomize"
echo "======================================="
echo ""

# Create base resources
mkdir -p kustomize/base
cp scripts/manifests/ray-custom-env.yaml kustomize/base/

# Create kustomization.yaml
cat > kustomize/base/kustomization.yaml << 'EOF'
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

resources:
  - ray-custom-env.yaml

commonLabels:
  app: ray-cluster
  version: v1.0.0

namespace: ray-cluster
EOF

# Deploy using Kustomize
echo "📦 Deploying Ray cluster..."
kubectl apply -k kustomize/base

echo -e "\n✅ Deployment complete!"
echo ""
echo "🎯 Access points:"
echo "• Ray Dashboard: http://<gpu-host>:30265"
echo "• Ray Client: ray://<gpu-host>:30001"
echo ""
echo "🔧 To customize for different environments:"
echo "kubectl apply -k kustomize/overlays/dev"
