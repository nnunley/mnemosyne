#!/bin/bash
# Minimal deployment - uses pre-built images from Docker Hub

set -e

# Configuration
WORKER_HOST=${1:-<gpu-host>}
NAS_HOST=${2:-as6604t-b9cb}
SSH_USER=${3:-ndn}
SSH_NAS_USER=${4:-norman}

echo "🚀 Minimal SEDD Deployment (using Docker volumes)"
echo "================================================"
echo "Worker: $WORKER_HOST"
echo "NAS: $NAS_HOST"
echo ""

# Create minimal docker-compose for NAS (storage only)
cat > /tmp/storage-compose.yml << 'EOF'
version: '3.8'

volumes:
  minio-data:
  redis-data:

services:
  minio:
    image: minio/minio:latest
    container_name: sedd-minio
    ports:
      - "9000:9000"
      - "9001:9001"
    volumes:
      - minio-data:/data
    environment:
      MINIO_ROOT_USER: <MINIO_KEY>
      MINIO_ROOT_PASSWORD: <MINIO_KEY>
    command: server /data --console-address ":9001"
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    container_name: sedd-redis
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data
    restart: unless-stopped
EOF

# Create minimal docker-compose for Worker (Ray + GPUs)
cat > /tmp/worker-compose.yml << 'EOF'
version: '3.8'

services:
  ray-worker:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-worker
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=all
      - RAY_ADDRESS=ray://NAS_HOST:10001
    network_mode: host
    restart: unless-stopped
    command: ["ray", "start", "--address=NAS_HOST:10001", "--num-gpus=2", "--block"]
EOF

# Replace NAS_HOST in worker compose
sed -i.bak "s/NAS_HOST/$NAS_HOST/g" /tmp/worker-compose.yml

# Deploy to NAS
echo "📦 Deploying storage to NAS..."
scp /tmp/storage-compose.yml "$SSH_NAS_USER@$NAS_HOST":~/
ssh "$SSH_NAS_USER@$NAS_HOST" "docker-compose -f storage-compose.yml up -d"

# Wait for storage
sleep 5

# Setup MinIO buckets
echo "🪣 Setting up storage buckets..."
ssh "$SSH_NAS_USER@$NAS_HOST" "
  docker run --rm --network host minio/mc alias set minio http://localhost:9000 <MINIO_KEY> <MINIO_KEY> &&
  docker run --rm --network host minio/mc mb --ignore-existing minio/datasets &&
  docker run --rm --network host minio/mc mb --ignore-existing minio/checkpoints &&
  docker run --rm --network host minio/mc mb --ignore-existing minio/models
" || echo "Buckets may already exist"

# Deploy to Worker
echo "⚙️ Deploying Ray worker..."
scp /tmp/worker-compose.yml "$SSH_USER@$WORKER_HOST":~/
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f worker-compose.yml up -d"

# Cleanup
rm /tmp/storage-compose.yml /tmp/worker-compose.yml*

echo ""
echo "✅ Deployment complete!"
echo ""
echo "📊 Services:"
echo "• MinIO S3: http://$NAS_HOST:9001 (<MINIO_KEY>/<MINIO_KEY>)"
echo "• Redis: $NAS_HOST:6379"
echo "• Ray Worker: Running on $WORKER_HOST with GPUs"
echo ""
echo "🎯 Next steps:"
echo "1. Deploy Ray head node somewhere"
echo "2. Upload training data to MinIO"
echo "3. Start training with Ray"
