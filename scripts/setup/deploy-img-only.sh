#!/usr/bin/env bash
# Deploy using images from MicroK8s registry (no Docker required)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Ray cluster (Docker-free)"
echo "====================================="
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: ${REGISTRY_URL}/sedd-ray-worker:latest"
echo "  - Namespace: ${RAY_NAMESPACE}"
echo ""

# Check if image exists in registry
echo "🔍 Checking registry for image..."
if curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | grep -q "latest"; then
    echo "✅ Image found in registry"
else
    echo "⚠️  Image not found in registry. Run: ./scripts/setup/build-push-img-only.sh"
    exit 1
fi

# Generate manifests with registry URL
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

echo ""
echo "📝 Generating manifests..."
kubectl kustomize kustomize/base > "$TEMP_DIR/manifests.yaml"

# Update image references to use registry
echo "🔄 Updating image references..."
sed -i.bak "s|image: sedd-ray-worker:latest|image: ${REGISTRY_URL}/sedd-ray-worker:latest|g" "$TEMP_DIR/manifests.yaml"

# Show what will be deployed
echo ""
echo "📋 Images that will be used:"
grep -E "image: .*sedd-ray-worker" "$TEMP_DIR/manifests.yaml" | sort -u

# Create namespace first
echo ""
echo "📦 Creating namespace..."
kubectl create namespace ${RAY_NAMESPACE} --dry-run=client -o yaml | kubectl apply -f -

# Apply the manifests
echo ""
echo "📦 Applying manifests..."
kubectl apply -f "$TEMP_DIR/manifests.yaml"

echo ""
echo "✅ Deployment initiated!"
echo ""
echo "🔍 Monitoring deployment:"
echo ""

# Watch the deployment
kubectl get pods -n ${RAY_NAMESPACE} --watch
