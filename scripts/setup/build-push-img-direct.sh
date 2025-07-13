#!/usr/bin/env bash
# Build and push directly with img (no Docker daemon required)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🏗️  Building and pushing with img (daemon-less)"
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

# Build and push with img
echo "🏗️  Building and pushing on Linux workstation..."
ssh "${LINUX_SSH}" bash << EOF
cd /tmp/sedd-build

# Configure img to trust the insecure registry
mkdir -p ~/.config/img
cat > ~/.config/img/config.json << 'IMGCONFIG'
{
  "insecure-registries": ["${REGISTRY_URL}"]
}
IMGCONFIG

echo "📦 Building with img..."
~/.local/bin/img build -t ${REGISTRY_URL}/sedd-ray-worker:latest -f docker/Dockerfile.ray-worker .

echo "📤 Pushing to registry..."
~/.local/bin/img push ${REGISTRY_URL}/sedd-ray-worker:latest

echo "✅ Build and push complete!"
EOF

# Cleanup
echo "🧹 Cleaning up..."
rm -rf "$BUILD_DIR"
ssh "${LINUX_SSH}" "rm -rf /tmp/sedd-build"

echo ""
echo "✅ Image built and pushed successfully with img!"
echo ""
echo "🎯 Registry image: ${REGISTRY_URL}/sedd-ray-worker:latest"
echo ""
echo "📊 Verify in registry:"
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
