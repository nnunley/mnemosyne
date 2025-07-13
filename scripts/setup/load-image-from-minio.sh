#!/usr/bin/env bash
# Load Docker image from MinIO storage

set -e

# Configuration
IMAGE_NAME="sedd-ray-worker"
TAG="latest"
MINIO_ENDPOINT="<nas-host>:9000"
MINIO_ACCESS_KEY="admin"
MINIO_SECRET_KEY="sedd-training-2025"
MINIO_BUCKET="docker-images"

echo "📦 Loading Docker image from MinIO"
echo "================================="

# Install MinIO client if not present
if ! command -v mc &> /dev/null; then
    echo "📦 Installing MinIO client..."
    curl -sL https://dl.min.io/client/mc/release/darwin-amd64/mc -o /tmp/mc
    chmod +x /tmp/mc
    MC_CMD="/tmp/mc"
else
    MC_CMD="mc"
fi

# Configure MinIO client
echo "🔧 Configuring MinIO client..."
$MC_CMD alias set minio http://${MINIO_ENDPOINT} ${MINIO_ACCESS_KEY} ${MINIO_SECRET_KEY}

# Check if image exists in MinIO
echo "🔍 Checking if image exists in MinIO..."
if ! $MC_CMD ls minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.tar &>/dev/null; then
    echo "❌ Image not found in MinIO. Please build it first with:"
    echo "   ./docker/build-with-minio.sh"
    exit 1
fi

# Download image metadata
echo "📄 Downloading image metadata..."
$MC_CMD cp minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.json /tmp/${IMAGE_NAME}-${TAG}.json

# Display metadata
echo "📊 Image information:"
cat /tmp/${IMAGE_NAME}-${TAG}.json | jq . 2>/dev/null || cat /tmp/${IMAGE_NAME}-${TAG}.json

# Download tar file
echo "⬇️  Downloading image tar file..."
$MC_CMD cp minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.tar /tmp/${IMAGE_NAME}-${TAG}.tar

# Import into MicroK8s
echo "📥 Importing image into MicroK8s..."
microk8s ctr image import /tmp/${IMAGE_NAME}-${TAG}.tar

# Verify import
echo "✅ Verifying image import..."
microk8s ctr image ls | grep ${IMAGE_NAME} || echo "⚠️  Image not found in MicroK8s"

# Cleanup
echo "🧹 Cleaning up temporary files..."
rm -f /tmp/${IMAGE_NAME}-${TAG}.tar /tmp/${IMAGE_NAME}-${TAG}.json /tmp/mc

echo "✅ Docker image loaded from MinIO successfully!"
echo ""
echo "🎯 Image: ${IMAGE_NAME}:${TAG}"
echo "🚀 Ready to deploy with: kubectl apply -k kustomize/base"
echo ""
echo "🔧 To verify image is available:"
echo "   microk8s ctr image ls | grep ${IMAGE_NAME}"
