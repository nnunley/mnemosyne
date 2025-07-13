#!/usr/bin/env bash
# Import Docker image to img and push to registry

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🔄 Converting Docker image to img and pushing"
echo "==========================================="
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: sedd-ray-worker:latest"
echo ""

# Import Docker image to img and push
ssh "${LINUX_SSH}" bash << EOF
echo "1️⃣ Saving Docker image..."
docker save sedd-ray-worker:latest -o /tmp/sedd-ray-worker.tar

echo "2️⃣ Importing to img..."
~/.local/bin/img load -i /tmp/sedd-ray-worker.tar

echo "3️⃣ Listing img images..."
~/.local/bin/img ls | grep sedd

echo "4️⃣ Tagging for registry..."
~/.local/bin/img tag sedd-ray-worker:latest ${REGISTRY_URL}/sedd-ray-worker:latest

echo "5️⃣ Configuring img for insecure registry..."
mkdir -p ~/.config/img
echo '{"insecure-registries": ["${REGISTRY_URL}"]}' > ~/.config/img/config.json

echo "6️⃣ Pushing to registry..."
~/.local/bin/img push ${REGISTRY_URL}/sedd-ray-worker:latest

echo "7️⃣ Cleaning up..."
rm -f /tmp/sedd-ray-worker.tar

echo "✅ Successfully pushed to registry!"
EOF

echo ""
echo "📊 Verifying in registry:"
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq .
