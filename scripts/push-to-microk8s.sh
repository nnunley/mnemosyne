#!/bin/bash
# Push to MicroK8s registry from local Docker

set -e

REGISTRY="<gpu-host>:32000"

echo "📦 Pushing to MicroK8s registry..."

# Note: Images should already be pulled from previous script
# Tag for MicroK8s registry
docker tag postgres:15-alpine ${REGISTRY}/postgres:15-alpine
docker tag grafana/grafana:latest ${REGISTRY}/grafana:latest

# Push to MicroK8s registry
docker push ${REGISTRY}/postgres:15-alpine
docker push ${REGISTRY}/grafana:latest

echo "✅ Pushed to MicroK8s registry!"
