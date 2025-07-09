#!/usr/bin/env bash
# Import existing Docker image directly into MicroK8s

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🐳 Importing existing Docker image into MicroK8s"
echo "=============================================="
echo ""
echo "📋 Configuration:"
echo "  - Linux Host: ${LINUX_HOST}"
echo "  - Docker Image: ${DOCKER_IMAGE_FULL}"
echo ""

# Check if image exists on Linux workstation
echo "🔍 Checking if image exists on Linux workstation..."
ssh "${LINUX_SSH}" "docker images | grep ${DOCKER_IMAGE_NAME}" || {
    echo "❌ Image ${DOCKER_IMAGE_FULL} not found on Linux workstation"
    echo "💡 Run: ./docker/build-on-linux.sh"
    exit 1
}

# Import directly into MicroK8s
echo ""
echo "📦 Importing image into MicroK8s (requires sudo on remote)..."
ssh -t "${LINUX_SSH}" << EOF
echo "🔧 Importing ${DOCKER_IMAGE_FULL}..."
docker save ${DOCKER_IMAGE_FULL} | sudo microk8s ctr image import -

echo ""
echo "✅ Verifying image in MicroK8s..."
sudo microk8s ctr images ls | grep ${DOCKER_IMAGE_NAME}
EOF

echo ""
echo "✅ Image imported successfully!"
echo ""
echo "🚀 Next steps:"
echo "1. Update deployment to use: ${DOCKER_IMAGE_FULL}"
echo "2. Deploy: kubectl apply -k kustomize/base"
