#!/usr/bin/env bash
# Build and push using buildah (rootless, no daemon required)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🏗️  Building and pushing with buildah (rootless)"
echo "=============================================="
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: ${REGISTRY_URL}/sedd-ray-worker:latest"
echo ""

# Create build context
BUILD_DIR="/tmp/sedd-build-$(date +%s)"
mkdir -p "$BUILD_DIR"

# Copy necessary files
echo "📁 Preparing build context..."
cp -r docker "$BUILD_DIR/"
cp -r training "$BUILD_DIR/"
cp -r src "$BUILD_DIR/"
cp pyproject.toml "$BUILD_DIR/" 2>/dev/null || true
cp requirements.txt "$BUILD_DIR/" 2>/dev/null || true

# Transfer to Linux workstation
echo "🚀 Transferring build context..."
rsync -avz "$BUILD_DIR/" "${LINUX_SSH}:/tmp/sedd-build/"

# Build and push with buildah
echo "🏗️  Building on Linux workstation..."
ssh "${LINUX_SSH}" bash << EOF
cd /tmp/sedd-build

# List current images
echo "📋 Current buildah images:"
buildah images

echo ""
echo "🏗️  Building with buildah..."
# Build the image
buildah bud -t ${REGISTRY_URL}/sedd-ray-worker:latest -f docker/Dockerfile.ray-worker .

echo ""
echo "📋 Images after build:"
buildah images

echo ""
echo "📤 Pushing to registry..."
# Push to insecure registry
buildah push --tls-verify=false ${REGISTRY_URL}/sedd-ray-worker:latest

echo ""
echo "✅ Build and push complete!"
EOF

# Cleanup
echo "🧹 Cleaning up..."
rm -rf "$BUILD_DIR"
ssh "${LINUX_SSH}" "rm -rf /tmp/sedd-build"

echo ""
echo "✅ Image built and pushed successfully with buildah!"
echo ""
echo "📊 Verify in registry:"
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq .
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
