#!/usr/bin/env bash
# Build and push to MicroK8s registry without sudo

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🏗️  Building and pushing via Docker registry"
echo "=========================================="
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Image: ${REGISTRY_IMAGE_FULL}"
echo ""

# Step 1: Build with Docker (no sudo needed)
echo "1️⃣ Building with Docker..."
ssh "${LINUX_SSH}" << EOF
cd ~
# Create build context
mkdir -p /tmp/sedd-build
cd /tmp/sedd-build

# Create minimal Dockerfile if not exists
if [ ! -f Dockerfile ]; then
cat > Dockerfile << 'DOCKERFILE'
FROM python:3.13-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip install --no-cache-dir \
    ray[default]==2.40.0 \
    torch \
    numpy \
    python-dotenv \
    transformers \
    datasets \
    wandb \
    optuna \
    boto3

# Copy application files
COPY training/ /app/
COPY src/ /app/src/

ENV PYTHONPATH=/app

CMD ["ray", "start", "--block"]
DOCKERFILE
fi

# Build the image
docker build -t ${REGISTRY_IMAGE_FULL} .

echo "✅ Image built successfully"
EOF

# Step 2: Push to registry
echo ""
echo "2️⃣ Pushing to MicroK8s registry..."
ssh "${LINUX_SSH}" << EOF
# Tag and push
docker push ${REGISTRY_IMAGE_FULL}

# Verify push
curl -s http://${REGISTRY_URL}/v2/_catalog | grep -q sedd-ray-worker && \
    echo "✅ Image successfully pushed to registry" || \
    echo "⚠️  Image may not be in registry"
EOF

# Step 3: Verify from Mac
echo ""
echo "3️⃣ Verifying from Mac..."
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq . || echo "Cannot verify tags"

echo ""
echo "✅ Build and push complete!"
echo ""
echo "📝 Next steps:"
echo "1. Deploy: kubectl apply -k kustomize/base"
echo "2. The cluster will pull from: ${REGISTRY_IMAGE_FULL}"
