#!/usr/bin/env bash
# Import existing Docker image to buildah and push to registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "📦 Importing and pushing with buildah"
echo "===================================="
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: sedd-ray-worker:latest"
echo ""

ssh "${LINUX_SSH}" bash << EOF
# Import from Docker daemon to buildah
echo "1️⃣ Importing Docker image to buildah..."
buildah from --name temp-container docker-daemon:sedd-ray-worker:latest

# Get the container ID
CONTAINER=\$(buildah containers -q)
echo "Container ID: \$CONTAINER"

# Commit to create image with registry tag
echo ""
echo "2️⃣ Creating image with registry tag..."
buildah commit \$CONTAINER ${REGISTRY_URL}/sedd-ray-worker:latest

# Remove temp container
buildah rm \$CONTAINER

# List images
echo ""
echo "3️⃣ Current buildah images:"
buildah images

# Push to registry
echo ""
echo "4️⃣ Pushing to registry..."
buildah push --tls-verify=false ${REGISTRY_URL}/sedd-ray-worker:latest

echo ""
echo "✅ Import and push complete!"
EOF

echo ""
echo "📊 Verify in registry:"
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq .
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
