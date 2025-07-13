#!/bin/bash
# Push monitoring images to NAS registry

set -e

REGISTRY="<nas-host>:5100"

echo "📦 Pushing monitoring images to NAS registry at ${REGISTRY}..."

# Pull images first
echo "📥 Pulling images..."
docker pull postgres:15-alpine
docker pull grafana/grafana:latest

# Tag for registry
echo "🏷️ Tagging images..."
docker tag postgres:15-alpine ${REGISTRY}/postgres:15-alpine
docker tag grafana/grafana:latest ${REGISTRY}/grafana/grafana:latest

# Push to registry
echo "📤 Pushing to registry..."
docker push ${REGISTRY}/postgres:15-alpine
docker push ${REGISTRY}/grafana/grafana:latest

echo "✅ Images pushed successfully!"
echo ""
echo "📝 Deployments are configured to use:"
echo "  - ${REGISTRY}/postgres:15-alpine"
echo "  - ${REGISTRY}/grafana/grafana:latest"
