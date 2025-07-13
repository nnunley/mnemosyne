#!/bin/bash
# Push monitoring images to local registry

set -e

REGISTRY="<gpu-host>:32000"

echo "📦 Pushing monitoring images to local registry..."

# Pull images to local machine first
echo "Pulling postgres:15-alpine..."
docker pull postgres:15-alpine || {
    echo "⚠️ Could not pull postgres:15-alpine"
}

echo "Pulling grafana/grafana:latest..."
docker pull grafana/grafana:latest || {
    echo "⚠️ Could not pull grafana/grafana:latest"
}

# Tag for local registry
echo "Tagging images..."
docker tag postgres:15-alpine ${REGISTRY}/postgres:15-alpine || true
docker tag grafana/grafana:latest ${REGISTRY}/grafana:latest || true

# Push to local registry
echo "Pushing to local registry..."
docker push ${REGISTRY}/postgres:15-alpine || {
    echo "⚠️ Could not push postgres to registry"
}

docker push ${REGISTRY}/grafana:latest || {
    echo "⚠️ Could not push grafana to registry"
}

echo "✅ Images pushed to local registry!"
echo ""
echo "📝 Update your deployments to use:"
echo "  - ${REGISTRY}/postgres:15-alpine"
echo "  - ${REGISTRY}/grafana:latest"
