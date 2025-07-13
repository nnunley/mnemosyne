#!/usr/bin/env bash
# Push Docker image to registry using podman

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "📦 Pushing to registry with podman"
echo "================================="
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: ${REGISTRY_URL}/sedd-ray-worker:latest"
echo ""

ssh "${LINUX_SSH}" bash << EOF
# Since the image is already tagged correctly in Docker, let's use podman-docker compatibility
echo "1️⃣ Pulling from Docker daemon to podman..."
podman pull docker-daemon:${REGISTRY_URL}/sedd-ray-worker:latest

echo ""
echo "2️⃣ Podman images:"
podman images | grep sedd

echo ""
echo "3️⃣ Pushing to registry..."
podman push --tls-verify=false ${REGISTRY_URL}/sedd-ray-worker:latest

echo ""
echo "✅ Push complete!"
EOF

echo ""
echo "📊 Verify in registry:"
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq .
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
