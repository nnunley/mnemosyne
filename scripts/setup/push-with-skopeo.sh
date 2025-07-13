#!/usr/bin/env bash
# Push existing images using skopeo (no daemon required)

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "📦 Pushing images with skopeo"
echo "============================"
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo ""

# Install and use skopeo
ssh "${LINUX_SSH}" bash << EOF
# Check if skopeo is installed
if ! command -v skopeo &> /dev/null; then
    echo "📦 Installing skopeo..."
    sudo apt-get update && sudo apt-get install -y skopeo
fi

echo "✅ skopeo version:"
skopeo --version

# Since we have the image in docker, we can copy it to the registry
echo ""
echo "📋 Docker images available:"
docker images | grep sedd-ray-worker

echo ""
echo "🔄 Copying image to registry using skopeo..."
# Copy from docker daemon to registry
skopeo copy --insecure-policy --dest-tls-verify=false \
    docker-daemon:sedd-ray-worker:latest \
    docker://${REGISTRY_URL}/sedd-ray-worker:latest

echo ""
echo "✅ Image pushed successfully!"
EOF

echo ""
echo "📊 Verify in registry:"
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq .
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
