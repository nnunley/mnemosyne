#!/usr/bin/env bash
# Deploy using localhost:32000 image (workaround for registry issues)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying with localhost:32000 workaround"
echo "==========================================="
echo ""
echo "📋 Using image: localhost:32000/sedd-ray-worker:latest"
echo ""

# Check if the image exists
ssh "${LINUX_SSH}" "docker images | grep 'localhost:32000/sedd-ray-worker' | head -1"

# Generate manifests
TEMP_DIR=$(mktemp -d)
trap "rm -rf $TEMP_DIR" EXIT

echo ""
echo "📝 Generating manifests..."
kubectl kustomize kustomize/base > "$TEMP_DIR/manifests.yaml"

# Update image references to use localhost:32000
echo "🔄 Updating image references to localhost:32000..."
sed -i.bak 's|image: sedd-ray-worker:latest|image: localhost:32000/sedd-ray-worker:latest|g' "$TEMP_DIR/manifests.yaml"

# Apply via SSH to ensure the image reference works on the node
echo ""
echo "📦 Deploying via SSH..."
scp "$TEMP_DIR/manifests.yaml" "${LINUX_SSH}:/tmp/"

ssh "${LINUX_SSH}" << 'EOF'
echo "Applying manifests on Linux workstation..."
kubectl apply -f /tmp/manifests.yaml

echo ""
echo "Checking deployment..."
kubectl get pods -n ray-cluster

# Clean up
rm -f /tmp/manifests.yaml
EOF

echo ""
echo "✅ Deployment initiated!"
echo ""
echo "🔍 Watch progress:"
echo "  kubectl get pods -n ray-cluster -w"
