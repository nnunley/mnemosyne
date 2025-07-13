#!/usr/bin/env bash
# Push Docker image to MicroK8s registry via SSH tunnel

set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"
REGISTRY_PORT="32000"
LINUX_HOST="<gpu-host>"
LINUX_USER="ndn"

echo "🐳 Pushing Docker image to MicroK8s registry"
echo "==========================================="

# Push the image from Linux workstation
ssh "$LINUX_USER@$LINUX_HOST" 'bash -s' << 'EOF'
set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"

echo "1️⃣ Tagging image for MicroK8s registry..."
docker tag ${IMAGE_NAME}:${TAG} <gpu-host>:32000/${IMAGE_NAME}:${TAG}

echo "2️⃣ Pushing to MicroK8s registry at <gpu-host>:32000..."
docker push <gpu-host>:32000/${IMAGE_NAME}:${TAG}

echo "3️⃣ Verifying push..."
curl -s http://localhost:32000/v2/_catalog | grep -q sedd-ray-worker && echo "✅ Image successfully pushed!" || echo "❌ Push verification failed"

echo "📊 Registry contents:"
curl -s http://localhost:32000/v2/_catalog | jq . || curl -s http://localhost:32000/v2/_catalog
EOF

echo ""
echo "✅ Done! Image should now be available as:"
echo "   <gpu-host>:32000/${IMAGE_NAME}:${TAG}"
