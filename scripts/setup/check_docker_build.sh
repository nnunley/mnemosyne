#!/usr/bin/env bash
# Check Docker build status on Linux workstation

LINUX_HOST="<gpu-host>"
LINUX_USER="ndn"
IMAGE_NAME="sedd-ray-worker"
TAG="latest"

echo "🔍 Checking Docker build status on Linux workstation..."

# Check if image exists
if ssh "$LINUX_USER@$LINUX_HOST" "docker images | grep -q $IMAGE_NAME"; then
    echo "✅ Image $IMAGE_NAME:$TAG built successfully!"

    # Check if tar file exists
    if ssh "$LINUX_USER@$LINUX_HOST" "ls -la /tmp/sedd-build/${IMAGE_NAME}-${TAG}.tar 2>/dev/null"; then
        echo "✅ Image tar file ready for import"

        # Download and import
        echo "📥 Downloading and importing image..."
        scp "$LINUX_USER@$LINUX_HOST:/tmp/sedd-build/${IMAGE_NAME}-${TAG}.tar" /tmp/
        microk8s ctr image import "/tmp/${IMAGE_NAME}-${TAG}.tar"
        rm "/tmp/${IMAGE_NAME}-${TAG}.tar"

        echo "✅ Image imported into MicroK8s successfully!"

        # Clean up remote files
        ssh "$LINUX_USER@$LINUX_HOST" "rm -rf /tmp/sedd-build"

        echo "🚀 Ready to deploy with: kubectl apply -k kustomize/base"
    else
        echo "⏳ Image built but tar file not created yet. Creating tar file..."
        ssh "$LINUX_USER@$LINUX_HOST" "cd /tmp/sedd-build && docker save ${IMAGE_NAME}:${TAG} > ${IMAGE_NAME}-${TAG}.tar"

        # Retry download
        echo "📥 Downloading and importing image..."
        scp "$LINUX_USER@$LINUX_HOST:/tmp/sedd-build/${IMAGE_NAME}-${TAG}.tar" /tmp/
        microk8s ctr image import "/tmp/${IMAGE_NAME}-${TAG}.tar"
        rm "/tmp/${IMAGE_NAME}-${TAG}.tar"

        echo "✅ Image imported into MicroK8s successfully!"
        ssh "$LINUX_USER@$LINUX_HOST" "rm -rf /tmp/sedd-build"
    fi
else
    echo "⏳ Build still in progress or failed. Checking build processes..."
    ssh "$LINUX_USER@$LINUX_HOST" "ps aux | grep docker | grep -v grep"

    echo ""
    echo "📊 Current Docker images:"
    ssh "$LINUX_USER@$LINUX_HOST" "docker images"

    echo ""
    echo "🔄 You can check build logs with:"
    echo "  ssh $LINUX_USER@$LINUX_HOST 'docker logs \$(docker ps -q --filter ancestor=python:3.13-slim)'"
fi
