#!/bin/bash

# Build custom GPU training image with pre-installed dependencies
# This avoids slow pip installs during training job startup

set -e

IMAGE_NAME="sedd-training-gpu"
IMAGE_TAG="v1.0"
FULL_IMAGE_NAME="${IMAGE_NAME}:${IMAGE_TAG}"

echo "🐳 Building custom GPU training image..."
echo "Image: ${FULL_IMAGE_NAME}"

# Build the image
docker build \
    -f docker/training-gpu.Dockerfile \
    -t ${FULL_IMAGE_NAME} \
    .

echo "✅ Built image: ${FULL_IMAGE_NAME}"

# Test the image
echo "🧪 Testing image..."
docker run --rm ${FULL_IMAGE_NAME} python -c "
import torch
import transformers
import datasets
import mlflow
print(f'✅ PyTorch: {torch.__version__}')
print(f'✅ Transformers: {transformers.__version__}')
print(f'✅ Datasets: {datasets.__version__}')
print(f'✅ MLflow: {mlflow.__version__}')
print(f'✅ CUDA available: {torch.cuda.is_available()}')
print('🚀 Training image ready!')
"

echo "✅ Image test passed!"

# Optional: Push to registry if configured
if [ -n "$DOCKER_REGISTRY" ]; then
    echo "📤 Pushing to registry: $DOCKER_REGISTRY"
    docker tag ${FULL_IMAGE_NAME} ${DOCKER_REGISTRY}/${FULL_IMAGE_NAME}
    docker push ${DOCKER_REGISTRY}/${FULL_IMAGE_NAME}
    echo "✅ Pushed to registry"
fi

echo "🎉 Custom training image ready: ${FULL_IMAGE_NAME}"
echo ""
echo "📝 To use in training jobs, replace:"
echo "  image: rayproject/ray:2.47.1-py311-gpu"
echo "with:"
echo "  image: ${FULL_IMAGE_NAME}"
echo ""
echo "This will eliminate pip install delays!"
