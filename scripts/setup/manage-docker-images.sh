#!/usr/bin/env bash
# Comprehensive Docker image management with MinIO

set -e

# Configuration
IMAGE_NAME="sedd-ray-worker"
TAG="latest"
MINIO_ENDPOINT="<nas-host>:9000"
MINIO_ACCESS_KEY="admin"
MINIO_SECRET_KEY="sedd-training-2025"
MINIO_BUCKET="docker-images"
LINUX_HOST="<gpu-host>"
LINUX_USER="ndn"

# Function to install MinIO client
install_mc() {
    if ! command -v mc &> /dev/null; then
        echo "📦 Installing MinIO client..."
        if [[ "$OSTYPE" == "darwin"* ]]; then
            curl -sL https://dl.min.io/client/mc/release/darwin-amd64/mc -o /tmp/mc
        else
            curl -sL https://dl.min.io/client/mc/release/linux-amd64/mc -o /tmp/mc
        fi
        chmod +x /tmp/mc
        MC_CMD="/tmp/mc"
    else
        MC_CMD="mc"
    fi
}

# Function to configure MinIO
configure_minio() {
    echo "🔧 Configuring MinIO client..."
    $MC_CMD alias set minio http://${MINIO_ENDPOINT} ${MINIO_ACCESS_KEY} ${MINIO_SECRET_KEY}
}

# Function to list images in MinIO
list_images() {
    echo "📋 Images in MinIO storage:"
    $MC_CMD ls minio/${MINIO_BUCKET}/ | grep -E "\.(tar|json)$" | sort
}

# Function to get image info
image_info() {
    local image_file="$1"
    if [[ -z "$image_file" ]]; then
        image_file="${IMAGE_NAME}-${TAG}"
    fi

    echo "📄 Image information for ${image_file}:"
    if $MC_CMD ls minio/${MINIO_BUCKET}/${image_file}.json &>/dev/null; then
        $MC_CMD cp minio/${MINIO_BUCKET}/${image_file}.json /tmp/${image_file}.json
        cat /tmp/${image_file}.json | jq . 2>/dev/null || cat /tmp/${image_file}.json
        rm -f /tmp/${image_file}.json
    else
        echo "❌ Metadata file not found"
    fi
}

# Function to build and upload image
build_and_upload() {
    echo "🏗️  Building and uploading image..."
    ./docker/build-with-minio.sh
}

# Function to load image from MinIO
load_image() {
    echo "📥 Loading image from MinIO..."
    ./scripts/setup/load-image-from-minio.sh
}

# Function to clean up old images
cleanup_old_images() {
    local keep_count=${1:-3}
    echo "🧹 Cleaning up old images (keeping latest ${keep_count})..."

    # List all tar files, sort by date, remove oldest
    $MC_CMD ls minio/${MINIO_BUCKET}/ | grep "\.tar$" | sort -k6,7 | head -n -${keep_count} | while read -r line; do
        local file=$(echo "$line" | awk '{print $NF}')
        local base_name=$(basename "$file" .tar)

        echo "🗑️  Removing old image: $file"
        $MC_CMD rm minio/${MINIO_BUCKET}/${file}
        $MC_CMD rm minio/${MINIO_BUCKET}/${base_name}.json 2>/dev/null || true
    done
}

# Function to verify image in MicroK8s
verify_image() {
    echo "✅ Verifying image in MicroK8s..."
    if microk8s ctr image ls | grep -q ${IMAGE_NAME}; then
        echo "✅ Image ${IMAGE_NAME}:${TAG} is available in MicroK8s"
        microk8s ctr image ls | grep ${IMAGE_NAME}
    else
        echo "❌ Image ${IMAGE_NAME}:${TAG} not found in MicroK8s"
        echo "💡 Run: $0 load"
    fi
}

# Function to show MinIO dashboard info
show_dashboard() {
    echo "🎯 MinIO Dashboard: http://${MINIO_ENDPOINT}"
    echo "🔑 Username: ${MINIO_ACCESS_KEY}"
    echo "🔑 Password: ${MINIO_SECRET_KEY}"
    echo "📁 Bucket: ${MINIO_BUCKET}"
}

# Main script logic
case "${1:-help}" in
    build)
        install_mc
        configure_minio
        build_and_upload
        ;;
    load)
        install_mc
        configure_minio
        load_image
        ;;
    list)
        install_mc
        configure_minio
        list_images
        ;;
    info)
        install_mc
        configure_minio
        image_info "$2"
        ;;
    verify)
        verify_image
        ;;
    cleanup)
        install_mc
        configure_minio
        cleanup_old_images "$2"
        ;;
    dashboard)
        show_dashboard
        ;;
    deploy)
        install_mc
        configure_minio
        verify_image
        echo "🚀 Deploying Ray cluster..."
        kubectl apply -k kustomize/base
        ;;
    help|*)
        echo "🐳 Docker Image Management with MinIO"
        echo "====================================="
        echo ""
        echo "Usage: $0 <command> [options]"
        echo ""
        echo "Commands:"
        echo "  build              Build image on Linux workstation and upload to MinIO"
        echo "  load               Download and load image from MinIO to MicroK8s"
        echo "  list               List all images in MinIO storage"
        echo "  info [image]       Show image metadata (default: ${IMAGE_NAME}-${TAG})"
        echo "  verify             Check if image is available in MicroK8s"
        echo "  cleanup [keep]     Remove old images (default: keep 3 latest)"
        echo "  dashboard          Show MinIO dashboard connection info"
        echo "  deploy             Verify image and deploy Ray cluster"
        echo "  help               Show this help message"
        echo ""
        echo "Examples:"
        echo "  $0 build           # Build and upload new image"
        echo "  $0 load            # Load image from MinIO"
        echo "  $0 list            # List all stored images"
        echo "  $0 cleanup 5       # Keep 5 latest images"
        echo "  $0 deploy          # Deploy Ray cluster"
        ;;
esac
