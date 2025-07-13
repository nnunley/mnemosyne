#!/usr/bin/env bash
# Build Docker images on Linux workstation and import to MicroK8s

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

echo "🐳 Building Docker image on Linux workstation"
echo "=============================================="

# Create temporary directory for build context
BUILD_DIR="/tmp/sedd-build-$(date +%s)"
mkdir -p "$BUILD_DIR"

# Copy files to build context
echo "📁 Preparing build context..."
cp -r docker "$BUILD_DIR/"
cp -r training "$BUILD_DIR/"
cp kustomize/base/.env "$BUILD_DIR/training/" 2>/dev/null || true

# Create build script for Linux
cat > "$BUILD_DIR/build-remote.sh" << 'EOF'
#!/bin/bash
set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"

echo "🔨 Building on Linux workstation..."
cd /tmp/sedd-build

# Build the image
docker build -f docker/Dockerfile.ray-worker -t ${IMAGE_NAME}:${TAG} .

# Save image to tar file
echo "💾 Saving image to tar file..."
docker save ${IMAGE_NAME}:${TAG} > ${IMAGE_NAME}-${TAG}.tar

echo "✅ Image built and saved successfully!"
echo "📊 Image size: $(docker images ${IMAGE_NAME}:${TAG} --format "table {{.Size}}" | tail -1)"
EOF

chmod +x "$BUILD_DIR/build-remote.sh"

# Transfer build context to Linux workstation
echo "🚀 Transferring build context to Linux workstation..."
rsync -avz --delete "$BUILD_DIR/" "${LINUX_SSH}:/tmp/sedd-build/"

# Execute build on Linux workstation
echo "🏗️  Building image on Linux workstation..."
ssh "${LINUX_SSH}" "cd /tmp/sedd-build && ./build-remote.sh"

# Import directly into MicroK8s on Linux workstation
echo "📦 Importing image directly into MicroK8s on Linux workstation..."
ssh "${LINUX_SSH}" 'bash -s' << EOF
cd /tmp/sedd-build
echo "🔧 Importing ${DOCKER_IMAGE_FULL} into MicroK8s..."
docker save ${DOCKER_IMAGE_FULL} | sudo microk8s ctr image import -

echo "✅ Verifying image in MicroK8s..."
sudo microk8s ctr images ls | grep ${DOCKER_IMAGE_NAME} || echo "Image not found in MicroK8s"
EOF

# Cleanup
echo "🧹 Cleaning up..."
rm -rf "$BUILD_DIR"
ssh "${LINUX_SSH}" "rm -rf /tmp/sedd-build"

echo "✅ Docker image built on Linux and imported successfully!"
echo ""
echo "🎯 Image: ${DOCKER_IMAGE_FULL}"
echo ""
echo "🔧 Next steps:"
echo "1. Update Kubernetes manifests to use: ${IMAGE_NAME}:${TAG}"
echo "2. Deploy with: kubectl apply -k kustomize/base"
