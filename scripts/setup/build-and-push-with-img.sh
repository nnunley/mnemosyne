#!/usr/bin/env bash
# Build container images using img and push to MicroK8s registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🏗️  Building and pushing container image with img"
echo "=============================================="
echo ""
echo "📋 Configuration:"
echo "  - Linux Host: ${LINUX_HOST}"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: ${REGISTRY_IMAGE_FULL}"
echo ""

# Create build script for remote execution
cat > /tmp/build-and-push-with-img.sh << 'EOF'
#!/bin/bash
set -e

# Variables passed from parent script
REGISTRY_URL="${REGISTRY_URL}"
IMAGE_NAME="sedd-ray-worker"
TAG="latest"
FULL_IMAGE="${REGISTRY_URL}/${IMAGE_NAME}:${TAG}"
BUILD_DIR="/tmp/sedd-build"

# Install img if not present
if ! command -v img &> /dev/null; then
    echo "📦 Installing img..."
    sudo apt-get update
    sudo apt-get install -y wget ca-certificates

    # Download img binary
    wget https://github.com/genuinetools/img/releases/download/v0.5.11/img-linux-amd64 -O /tmp/img
    chmod +x /tmp/img
    sudo mv /tmp/img /usr/local/bin/img

    echo "✅ img installed successfully"
fi

echo "🔍 img version:"
img version

cd $BUILD_DIR

# Configure img to trust the local registry
mkdir -p ~/.config/img
cat > ~/.config/img/config.json << IMGCONFIG
{
  "insecure-registries": ["${REGISTRY_URL}"]
}
IMGCONFIG

echo "🏗️  Building image with img..."
# Build the image using img
img build -t ${FULL_IMAGE} -f docker/Dockerfile.ray-worker .

echo "📤 Pushing to MicroK8s registry..."
# Push directly to MicroK8s registry
img push ${FULL_IMAGE}

echo "✅ Build and push complete!"
echo "📊 Verifying in registry..."
# Verify the image is in the registry
curl -s http://${REGISTRY_URL}/v2/_catalog | grep -q ${IMAGE_NAME} && \
    echo "✅ Image found in registry catalog" || \
    echo "⚠️  Image not found in registry catalog"

# Also import directly for local use
echo "📦 Also importing to MicroK8s ctr..."
img save ${FULL_IMAGE} | sudo microk8s ctr image import -
EOF

# Export variables for the remote script
cat > /tmp/build-vars.sh << EOF
export REGISTRY_URL="${REGISTRY_URL}"
export LINUX_HOST="${LINUX_HOST}"
EOF

# Create temporary build directory
BUILD_DIR="/tmp/sedd-build-$(date +%s)"
mkdir -p "$BUILD_DIR"

# Copy build context
echo "📁 Preparing build context..."
cp -r docker "$BUILD_DIR/"
cp -r training "$BUILD_DIR/"
cp -r src "$BUILD_DIR/"
cp pyproject.toml "$BUILD_DIR/"
cp requirements.txt "$BUILD_DIR/"

# Transfer to Linux workstation
echo "🚀 Transferring build context..."
rsync -avz "$BUILD_DIR/" "${LINUX_SSH}:/tmp/sedd-build/"
scp /tmp/build-and-push-with-img.sh "${LINUX_SSH}:/tmp/"
scp /tmp/build-vars.sh "${LINUX_SSH}:/tmp/"

# Execute build on Linux workstation
echo "🏗️  Building on Linux workstation..."
ssh "${LINUX_SSH}" "source /tmp/build-vars.sh && chmod +x /tmp/build-and-push-with-img.sh && /tmp/build-and-push-with-img.sh"

# Cleanup
echo "🧹 Cleaning up..."
rm -rf "$BUILD_DIR"
rm -f /tmp/build-and-push-with-img.sh /tmp/build-vars.sh
ssh "${LINUX_SSH}" "rm -rf /tmp/sedd-build /tmp/build-and-push-with-img.sh /tmp/build-vars.sh"

echo ""
echo "✅ Image built and pushed successfully!"
echo ""
echo "🎯 Registry image: ${REGISTRY_IMAGE_FULL}"
echo ""
echo "🚀 Next steps:"
echo "1. Update manifests to use: ${REGISTRY_IMAGE_FULL}"
echo "2. Deploy: kubectl apply -k kustomize/base"
echo "3. Check deployment: kubectl get pods -n ray-cluster"
