#!/usr/bin/env bash
# Build using buildkit directly (what img uses internally)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🏗️  Building with BuildKit"
echo "========================="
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

# Build using buildkit
echo "🏗️  Building on Linux workstation..."
ssh "${LINUX_SSH}" bash << EOF
cd /tmp/sedd-build

# Option 1: Use buildctl if available
if command -v buildctl &> /dev/null; then
    echo "Using buildctl..."
    buildctl build \
        --frontend dockerfile.v0 \
        --local context=. \
        --local dockerfile=docker \
        --output type=image,name=${REGISTRY_URL}/sedd-ray-worker:latest,push=true,registry.insecure=true
else
    echo "buildctl not found"

    # Option 2: Use docker buildx (buildkit-based)
    if command -v docker &> /dev/null; then
        echo "Using docker buildx..."
        # Enable buildx
        docker buildx create --use --name mybuilder --driver-opt env.BUILDKIT_STEP_LOG_MAX_SIZE=10485760 || true

        # Build and push with buildx
        docker buildx build \
            --platform linux/amd64 \
            -f docker/Dockerfile.ray-worker \
            -t ${REGISTRY_URL}/sedd-ray-worker:latest \
            --push \
            --output type=registry,registry.insecure=true \
            .
    else
        echo "Neither buildctl nor docker found"
        exit 1
    fi
fi
EOF

# Cleanup
echo "🧹 Cleaning up..."
rm -rf "$BUILD_DIR"
ssh "${LINUX_SSH}" "rm -rf /tmp/sedd-build"

echo ""
echo "✅ Build complete!"
echo ""
echo "📊 Verify in registry:"
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq .
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
