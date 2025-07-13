#!/bin/bash
# Deploy Ray with proper port configuration

WORKER_HOST=${1:-<gpu-host>}
SSH_USER=${2:-ndn}

echo "🚀 Deploying Ray Cluster (Fixed Port Configuration)"
echo "================================================="

# Stop existing containers
echo "🛑 Cleaning up existing containers..."
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f ray-auto-ports.yml down 2>/dev/null || true"
ssh "$SSH_USER@$WORKER_HOST" "docker rm -f sedd-ray-head sedd-ray-worker-2 2>/dev/null || true"

# Create compose file with proper port separation
cat > /tmp/ray-fixed.yml << 'EOF'
version: '3.8'

services:
  ray-head:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-head
    hostname: ray-head
    runtime: nvidia
    ports:
      - "6379:6379"      # Redis port
      - "10001:10001"    # Object manager port
      - "8265:8265"      # Dashboard port
    environment:
      - CUDA_VISIBLE_DEVICES=0
    command: >
      ray start
      --head
      --port=6379
      --object-manager-port=10001
      --dashboard-port=8265
      --dashboard-host=0.0.0.0
      --num-gpus=1
      --block
    restart: unless-stopped

  ray-worker:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-worker
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=1
      - RAY_ADDRESS=ray://ray-head:6379
    depends_on:
      - ray-head
    links:
      - ray-head
    command: >
      ray start
      --address=ray-head:6379
      --num-gpus=1
      --block
    restart: unless-stopped
EOF

echo "📤 Deploying to workstation..."
scp /tmp/ray-fixed.yml "$SSH_USER@$WORKER_HOST":~/

echo "🔄 Starting Ray cluster..."
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f ray-fixed.yml up -d"

echo "⏳ Waiting for cluster initialization (15s)..."
sleep 15

echo ""
echo "📊 Checking cluster status..."
ssh "$SSH_USER@$WORKER_HOST" "docker exec sedd-ray-head ray status" 2>/dev/null || echo "Status check pending..."

echo ""
echo "✅ Deployment Complete!"
echo ""
echo "🎯 Service Endpoints:"
echo "• Ray Dashboard: http://$WORKER_HOST:8265"
echo "• Ray API: ray://$WORKER_HOST:6379"
echo "• MinIO Console: http://as6604t-b9cb:9001 (<MINIO_KEY>/<MINIO_KEY>)"
echo "• MinIO S3: http://as6604t-b9cb:9000"
echo "• Redis Cache: as6604t-b9cb:6379"
echo ""
echo "📊 Distributed Resources:"
echo "• GPU 0: Ray Head (RTX 4070 Ti or RTX 3090)"
echo "• GPU 1: Ray Worker (RTX 4070 Ti or RTX 3090)"
echo "• Storage: S3-compatible MinIO on NAS"
echo ""

# Update test script with correct address
cat > test-ray-cluster.py << 'EOF'
#!/usr/bin/env python3
"""Test Ray cluster connectivity and GPU availability."""

import ray
import torch

try:
    # Connect to Ray cluster
    ray.init(address="ray://<gpu-host>:6379")

    # Check cluster resources
    print("🔍 Ray Cluster Info:")
    print(f"Nodes: {len(ray.nodes())}")
    print(f"Total CPUs: {ray.cluster_resources()['CPU']}")
    print(f"Total GPUs: {ray.cluster_resources().get('GPU', 0)}")
    print(f"Total Memory: {ray.cluster_resources()['memory'] / 1e9:.1f} GB")

    # Test GPU task
    @ray.remote(num_gpus=1)
    def check_gpu():
        return {
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
        }

    if ray.cluster_resources().get('GPU', 0) > 0:
        print("\n🎮 GPU Check:")
        result = ray.get(check_gpu.remote())
        for k, v in result.items():
            print(f"  {k}: {v}")
    else:
        print("\n⚠️  No GPUs detected in cluster")

    ray.shutdown()
    print("\n✅ Cluster test complete!")

except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nMake sure:")
    print("1. Ray cluster is running on <gpu-host>")
    print("2. Port 6379 is accessible")
    print("3. You have ray[default] installed locally")
EOF

chmod +x test-ray-cluster.py

# Cleanup
rm /tmp/ray-fixed.yml

echo "🧪 Run './test-ray-cluster.py' to test the cluster"
