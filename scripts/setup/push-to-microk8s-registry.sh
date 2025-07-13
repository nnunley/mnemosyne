#!/usr/bin/env bash
# Push Docker image to MicroK8s registry

set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"
REGISTRY="localhost:32000"
LINUX_HOST="<gpu-host>"
LINUX_USER="ndn"

echo "🐳 Pushing Docker image to MicroK8s registry"
echo "==========================================="

# Execute on Linux workstation
ssh "$LINUX_USER@$LINUX_HOST" 'bash -s' << 'EOF'
set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"
REGISTRY="localhost:32000"

echo "1️⃣ Tagging image for MicroK8s registry..."
docker tag ${IMAGE_NAME}:${TAG} ${REGISTRY}/${IMAGE_NAME}:${TAG}

echo "2️⃣ Pushing to MicroK8s registry..."
docker push ${REGISTRY}/${IMAGE_NAME}:${TAG}

echo "3️⃣ Verifying image in registry..."
curl -s http://${REGISTRY}/v2/_catalog | jq . || echo "Registry catalog: $(curl -s http://${REGISTRY}/v2/_catalog)"

echo "✅ Image successfully pushed to MicroK8s registry!"
echo "🎯 Image available as: ${REGISTRY}/${IMAGE_NAME}:${TAG}"
EOF

echo ""
echo "✅ Done! Update your Kubernetes manifests to use:"
echo "   image: localhost:32000/${IMAGE_NAME}:${TAG}"
