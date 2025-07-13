#!/usr/bin/env bash
# Deploy using localhost:32000 registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Ray cluster with localhost registry"
echo "=============================================="
echo ""
echo "📋 Configuration:"
echo "  - Image: localhost:32000/sedd-ray-worker:latest"
echo "  - Namespace: ${RAY_NAMESPACE}"
echo ""

# Generate manifests with localhost registry
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

echo "📝 Generating manifests..."
kubectl kustomize kustomize/base > "$TEMP_DIR/manifests.yaml"

# Update image references to use localhost:32000
echo "🔄 Updating image references to localhost:32000..."
sed -i.bak 's|image: sedd-ray-worker:latest|image: localhost:32000/sedd-ray-worker:latest|g' "$TEMP_DIR/manifests.yaml"

# Show what will be deployed
echo ""
echo "📋 Images that will be used:"
grep -E "image: .*sedd-ray-worker" "$TEMP_DIR/manifests.yaml" | sort -u

# Apply the manifests
echo ""
echo "📦 Applying manifests..."
kubectl apply -f "$TEMP_DIR/manifests.yaml"

echo ""
echo "✅ Deployment initiated!"
echo ""
echo "🔍 Check deployment status:"
echo "  kubectl get pods -n ${RAY_NAMESPACE}"
echo ""
echo "📊 Watch pods starting:"
echo "  kubectl get pods -n ${RAY_NAMESPACE} -w"
