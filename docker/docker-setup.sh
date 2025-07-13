#!/bin/bash
# Docker-based SEDD Training Setup Script

set -e

echo "🐳 SEDD + SmolLM3 Docker Setup"
echo "================================"

# Function to check if Docker is running
check_docker() {
    if ! docker info >/dev/null 2>&1; then
        echo "❌ Docker is not running. Please start Docker first."
        exit 1
    fi
    echo "✅ Docker is running"
}

# Function to check Docker GPU support
check_gpu_support() {
    echo "🎮 Checking GPU support..."

    if docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then
        echo "✅ Docker GPU support is working"
    else
        echo "⚠️  GPU support not detected. Installing nvidia-container-toolkit..."

        # Install nvidia-container-toolkit if on Ubuntu/Debian
        if command -v apt-get >/dev/null 2>&1; then
            distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
            curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | sudo apt-key add -
            curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

            sudo apt-get update
            sudo apt-get install -y nvidia-container-toolkit
            sudo systemctl restart docker

            echo "✅ nvidia-container-toolkit installed"
        else
            echo "❌ Please install nvidia-container-toolkit manually for your system"
            exit 1
        fi
    fi
}

# Function to build the Docker image
build_image() {
    echo "🔨 Building SEDD training image..."
    docker build -t sedd-training:latest .
    echo "✅ Image built successfully"
}

# Function to create necessary directories
setup_directories() {
    echo "📁 Setting up directories..."

    # Create data directories if they don't exist
    mkdir -p data checkpoints logs

    # Set permissions
    chmod 755 data checkpoints logs

    echo "✅ Directories created"
}

# Function to test the setup
test_setup() {
    echo "🧪 Testing Docker setup..."

    # Test basic container functionality
    docker run --rm sedd-training:latest python -c "import torch; print(f'PyTorch: {torch.__version__}')"

    # Test GPU access
    if docker run --rm --gpus all sedd-training:latest python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')" 2>/dev/null; then
        echo "✅ GPU access confirmed"
    else
        echo "⚠️  GPU access test failed"
    fi

    echo "✅ Setup test completed"
}

# Function to start the distributed training cluster
start_cluster() {
    echo "🚀 Starting distributed training cluster..."

    # Start head node and worker
    docker-compose up -d ray-head ray-worker

    # Wait for cluster to be ready
    echo "⏳ Waiting for cluster to initialize..."
    sleep 10

    # Check cluster status
    docker exec sedd-ray-head ray status

    echo "✅ Cluster is ready!"
    echo ""
    echo "📊 Ray Dashboard: http://localhost:8265"
    echo "🏋️  Start training: docker-compose --profile training up trainer"
    echo "🛑 Stop cluster: docker-compose down"
}

# Main execution
main() {
    case "${1:-setup}" in
        "setup")
            check_docker
            check_gpu_support
            setup_directories
            build_image
            test_setup
            echo ""
            echo "🎉 Setup complete! Run './docker/docker-setup.sh start' to begin training"
            ;;
        "start")
            check_docker
            start_cluster
            ;;
        "stop")
            echo "🛑 Stopping cluster..."
            docker-compose down
            ;;
        "rebuild")
            echo "🔄 Rebuilding image..."
            docker-compose build --no-cache
            ;;
        "status")
            docker-compose ps
            docker exec sedd-ray-head ray status 2>/dev/null || echo "Cluster not running"
            ;;
        *)
            echo "Usage: $0 {setup|start|stop|rebuild|status}"
            echo ""
            echo "Commands:"
            echo "  setup   - Initial setup (build image, test GPU)"
            echo "  start   - Start the Ray cluster"
            echo "  stop    - Stop the cluster"
            echo "  rebuild - Rebuild Docker image"
            echo "  status  - Show cluster status"
            ;;
    esac
}

main "$@"
