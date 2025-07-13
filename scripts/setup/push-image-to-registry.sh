#!/usr/bin/env bash
# Push Docker image to MicroK8s registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🐳 Pushing Docker image to MicroK8s registry"
echo "==========================================="

# Execute on Linux workstation
ssh "${LINUX_SSH}" 'bash -s' << EOF
set -e

IMAGE_NAME="${DOCKER_IMAGE_NAME}"
TAG="${DOCKER_IMAGE_TAG}"
REGISTRY="${REGISTRY_URL}"

echo "📋 Current Docker images:"
docker images | grep \${IMAGE_NAME} || echo "Image not found locally"

echo ""
echo "1️⃣ Tagging image for registry..."
docker tag \${IMAGE_NAME}:\${TAG} \${REGISTRY}/\${IMAGE_NAME}:\${TAG}

echo "2️⃣ Pushing to MicroK8s registry..."
docker push \${REGISTRY}/\${IMAGE_NAME}:\${TAG}

echo ""
echo "3️⃣ Verifying image in registry..."
curl -s http://\${REGISTRY}/v2/_catalog | jq . || curl -s http://\${REGISTRY}/v2/_catalog

echo ""
echo "4️⃣ Checking image tags..."
curl -s http://\${REGISTRY}/v2/\${IMAGE_NAME}/tags/list | jq . || curl -s http://\${REGISTRY}/v2/\${IMAGE_NAME}/tags/list

echo ""
echo "✅ Image successfully pushed to registry!"
EOF

echo ""
echo "✅ Done! Image is now available in MicroK8s registry"
echo ""
echo "📋 To use in Kubernetes:"
echo "   image: ${REGISTRY}/${IMAGE_NAME}:${TAG}"
echo "   imagePullPolicy: IfNotPresent"
