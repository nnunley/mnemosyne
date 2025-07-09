#!/usr/bin/env bash
# Build container images using img (no Docker daemon required)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🏗️  Building container image with img"
echo "===================================="
echo ""
echo "📋 Configuration:"
echo "  - Linux Host: ${LINUX_HOST}"
echo "  - Image: ${DOCKER_IMAGE_FULL}"
echo ""

# Create build script for remote execution
cat > /tmp/build-with-img.sh << 'EOF'
#!/bin/bash
set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"
BUILD_DIR="/tmp/sedd-build"

# Install img if not present
if ! command -v img &> /dev/null; then
    echo "📦 Installing img..."
    sudo apt-get update
    sudo apt-get install -y wget

    # Download img binary
    wget https://github.com/genuinetools/img/releases/download/v0.5.11/img-linux-amd64 -O /tmp/img
    chmod +x /tmp/img
    sudo mv /tmp/img /usr/local/bin/img

    echo "✅ img installed successfully"
fi

echo "🔍 img version:"
img version

cd $BUILD_DIR

echo "🏗️  Building image with img..."
# Build the image using img (no daemon required!)
img build -t ${IMAGE_NAME}:${TAG} -f docker/Dockerfile.ray-worker .

echo "💾 Saving image..."
img save ${IMAGE_NAME}:${TAG} > ${IMAGE_NAME}-${TAG}.tar

echo "📦 Importing to MicroK8s..."
sudo microk8s ctr image import ${IMAGE_NAME}-${TAG}.tar

echo "✅ Build complete!"
echo "📊 Images in MicroK8s:"
sudo microk8s ctr images ls | grep ${IMAGE_NAME}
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
scp /tmp/build-with-img.sh "${LINUX_SSH}:/tmp/"

# Execute build on Linux workstation
echo "🏗️  Building on Linux workstation..."
ssh "${LINUX_SSH}" "chmod +x /tmp/build-with-img.sh && /tmp/build-with-img.sh"

# Cleanup
echo "🧹 Cleaning up..."
rm -rf "$BUILD_DIR"
rm -f /tmp/build-with-img.sh
ssh "${LINUX_SSH}" "rm -rf /tmp/sedd-build /tmp/build-with-img.sh"

echo ""
echo "✅ Image built and imported successfully!"
echo ""
echo "🚀 Next steps:"
echo "1. Deploy: kubectl apply -k kustomize/base"
echo "2. Check deployment: kubectl get pods -n ray-cluster"
