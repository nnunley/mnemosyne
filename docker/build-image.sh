#!/usr/bin/env bash
# Build Docker image for Ray workers

set -e

# Configuration
IMAGE_NAME="sedd-ray-worker"
TAG="latest"

echo "🐳 Building Docker image for SEDD Ray workers"
echo "============================================"

# Build image
echo "📦 Building image: ${IMAGE_NAME}:${TAG}"
docker build -f docker/Dockerfile.ray-worker -t ${IMAGE_NAME}:${TAG} .

# For MicroK8s, we need to save and import the image
echo "📦 Saving image for MicroK8s import..."
docker save ${IMAGE_NAME}:${TAG} > /tmp/${IMAGE_NAME}-${TAG}.tar

# Import into MicroK8s
echo "📥 Importing image into MicroK8s..."
microk8s ctr image import /tmp/${IMAGE_NAME}-${TAG}.tar

# Cleanup
rm /tmp/${IMAGE_NAME}-${TAG}.tar

echo "✅ Docker image built and imported successfully!"
echo ""
echo "🎯 Image: ${IMAGE_NAME}:${TAG}"
echo "📊 Size: $(docker images ${IMAGE_NAME}:${TAG} --format "table {{.Size}}" | tail -1)"
echo ""
echo "🔧 Next steps:"
echo "1. Update Kubernetes manifests to use: ${IMAGE_NAME}:${TAG}"
echo "2. Deploy with: kubectl apply -k kustomize/base"
