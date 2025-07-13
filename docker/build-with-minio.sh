#!/usr/bin/env bash
# Build Docker images on Linux workstation and store in MinIO

set -e

# Configuration
IMAGE_NAME="sedd-ray-worker"
TAG="latest"
LINUX_HOST="<gpu-host>"
LINUX_USER="ndn"
MINIO_ENDPOINT="<nas-host>:9000"
MINIO_ACCESS_KEY="admin"
MINIO_SECRET_KEY="sedd-training-2025"
MINIO_BUCKET="docker-images"

echo "🐳 Building Docker image with MinIO storage"
echo "=========================================="

# Create temporary directory for build context
BUILD_DIR="/tmp/sedd-build-$(date +%s)"
mkdir -p "$BUILD_DIR"

# Copy files to build context
echo "📁 Preparing build context..."
cp -r docker "$BUILD_DIR/"
cp -r training "$BUILD_DIR/"
cp kustomize/base/.env "$BUILD_DIR/training/" 2>/dev/null || true

# Create build script for Linux with MinIO upload
cat > "$BUILD_DIR/build-with-minio.sh" << 'EOF'
#!/bin/bash
set -e

IMAGE_NAME="sedd-ray-worker"
TAG="latest"
MINIO_ENDPOINT="<nas-host>:9000"
MINIO_ACCESS_KEY="admin"
MINIO_SECRET_KEY="sedd-training-2025"
MINIO_BUCKET="docker-images"

echo "🔨 Building Docker image..."
cd /tmp/sedd-build

# Build the image
docker build -f docker/Dockerfile.ray-worker -t ${IMAGE_NAME}:${TAG} .

# Save image to tar file
echo "💾 Saving image to tar file..."
docker save ${IMAGE_NAME}:${TAG} > ${IMAGE_NAME}-${TAG}.tar

# Install MinIO client if not present
if ! command -v mc &> /dev/null; then
    echo "📦 Installing MinIO client..."
    curl -sL https://dl.min.io/client/mc/release/linux-amd64/mc -o /tmp/mc
    chmod +x /tmp/mc
    MC_CMD="/tmp/mc"
else
    MC_CMD="mc"
fi

# Configure MinIO client
echo "🔧 Configuring MinIO client..."
$MC_CMD alias set minio http://${MINIO_ENDPOINT} ${MINIO_ACCESS_KEY} ${MINIO_SECRET_KEY}

# Create bucket if it doesn't exist
$MC_CMD mb minio/${MINIO_BUCKET} 2>/dev/null || true

# Upload tar file to MinIO
echo "⬆️  Uploading image to MinIO..."
$MC_CMD cp ${IMAGE_NAME}-${TAG}.tar minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.tar

# Generate metadata
echo "📄 Generating metadata..."
IMAGE_SIZE=$(du -h ${IMAGE_NAME}-${TAG}.tar | cut -f1)
BUILD_DATE=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
DOCKER_IMAGE_ID=$(docker images ${IMAGE_NAME}:${TAG} --format "{{.ID}}")

cat > ${IMAGE_NAME}-${TAG}.json << EOL
{
    "name": "${IMAGE_NAME}",
    "tag": "${TAG}",
    "file": "${IMAGE_NAME}-${TAG}.tar",
    "size": "${IMAGE_SIZE}",
    "build_date": "${BUILD_DATE}",
    "docker_image_id": "${DOCKER_IMAGE_ID}",
    "platform": "linux/amd64",
    "dependencies": {
        "python": "3.13-slim",
        "ray": "latest",
        "torch": "latest",
        "cuda": "available"
    }
}
EOL

# Upload metadata
$MC_CMD cp ${IMAGE_NAME}-${TAG}.json minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.json

echo "✅ Image built and stored in MinIO successfully!"
echo "📊 Image size: $IMAGE_SIZE"
echo "🎯 MinIO location: minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.tar"
echo "📄 Metadata: minio/${MINIO_BUCKET}/${IMAGE_NAME}-${TAG}.json"
EOF

chmod +x "$BUILD_DIR/build-with-minio.sh"

# Transfer build context to Linux workstation
echo "🚀 Transferring build context to Linux workstation..."
rsync -avz --delete "$BUILD_DIR/" "$LINUX_USER@$LINUX_HOST:/tmp/sedd-build/"

# Execute build on Linux workstation
echo "🏗️  Building image on Linux workstation..."
ssh "$LINUX_USER@$LINUX_HOST" "cd /tmp/sedd-build && ./build-with-minio.sh"

# Cleanup local build directory
echo "🧹 Cleaning up local build directory..."
rm -rf "$BUILD_DIR"

echo "✅ Docker image built and stored in MinIO successfully!"
echo ""
echo "🎯 Next steps:"
echo "1. Load image from MinIO: ./scripts/setup/load-image-from-minio.sh"
echo "2. Deploy with: kubectl apply -k kustomize/base"
echo "3. Check MinIO: http://<nas-host>:9000 (admin/sedd-training-2025)"
