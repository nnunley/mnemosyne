#!/usr/bin/env bash
# Build custom Ray image with Python 3.13 and project dependencies

echo "🐳 Building Custom Ray Image"
echo "============================"
echo ""

# Change to project root
cd "$(dirname "$0")/.."

# Build the image
echo "📦 Building sedd-ray:latest..."
docker build -f docker/Dockerfile.ray-custom -t sedd-ray:latest .

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Image built successfully!"
    echo ""
    echo "🔍 Image details:"
    docker images sedd-ray:latest
    echo ""
    echo "🧪 Testing image:"
    docker run --rm sedd-ray:latest python -c "
import sys
print('Python version:', sys.version)
import ray
print('Ray version:', ray.__version__)
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
"
else
    echo "❌ Build failed!"
    exit 1
fi

echo ""
echo "🎯 Next steps:"
echo "1. Update Kubernetes manifests to use sedd-ray:latest"
echo "2. Push to container registry if needed"
echo "3. Deploy to cluster"
