#!/bin/bash
# Final consolidated deployment

WORKER_HOST=${1:-<gpu-host>}
SSH_USER=${2:-ndn}

echo "🚀 Final SEDD Distributed Training Setup"
echo "======================================"
echo ""

# Check what's already running
echo "📊 Current Status:"
echo "• Storage on NAS:"
ssh <user>@as6604t-b9cb "docker ps --format '  {{.Names}} ({{.Status}})' | grep sedd" 2>/dev/null || echo "  None"
echo "• Services on Workstation:"
ssh "$SSH_USER@$WORKER_HOST" "docker ps --format '  {{.Names}} ({{.Status}})' | grep sedd" 2>/dev/null || echo "  None"
echo ""

# Create final Ray cluster configuration
cat > /tmp/ray-final.yml << 'EOF'
version: '3.8'

services:
  ray-head:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-head
    hostname: ray-head
    environment:
      - RAY_HEAD_PORT=10001
      - RAY_DASHBOARD_PORT=8266  # Changed to avoid conflict
    ports:
      - "10001:10001"
      - "8266:8266"  # Changed port
    runtime: nvidia  # Give head node GPU access too
    command: ["ray", "start", "--head", "--port=10001", "--dashboard-port=8266", "--dashboard-host=0.0.0.0", "--num-gpus=1", "--block"]
    restart: unless-stopped

  ray-worker:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-worker-2
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=1  # Use second GPU
      - RAY_ADDRESS=ray://localhost:10001
    network_mode: host
    restart: unless-stopped
    command: ["ray", "start", "--address=localhost:10001", "--num-gpus=1", "--block"]
    depends_on:
      - ray-head
EOF

echo "📤 Deploying Ray cluster on workstation..."
scp /tmp/ray-final.yml "$SSH_USER@$WORKER_HOST":~/

echo "🔄 Starting Ray services..."
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f ray-final.yml up -d"

echo "⏳ Waiting for cluster formation (20s)..."
sleep 20

echo ""
echo "📊 Ray Cluster Status:"
ssh "$SSH_USER@$WORKER_HOST" "docker exec sedd-ray-head ray status 2>/dev/null" || echo "  ⚠️  Status pending..."

echo ""
echo "✅ Deployment Complete!"
echo ""
echo "🎯 Service Endpoints:"
echo "• Ray Dashboard: http://$WORKER_HOST:8266"
echo "• Ray API: ray://$WORKER_HOST:10001"
echo "• MinIO Console: http://as6604t-b9cb:9001 (<MINIO_KEY>/<MINIO_KEY>)"
echo "• MinIO S3: http://as6604t-b9cb:9000"
echo "• Redis: as6604t-b9cb:6379"
echo ""
echo "💻 Resources:"
echo "• 2 GPUs (RTX 4070 Ti + RTX 3090) distributed across Ray nodes"
echo "• S3-compatible storage on NAS"
echo "• Redis for caching and coordination"
echo ""
echo "🏃 Quick Test:"
echo "python test-ray-cluster.py"

# Create a test script
cat > test-ray-cluster.py << 'EOF'
#!/usr/bin/env python3
"""Test Ray cluster connectivity and GPU availability."""

import ray
import torch

# Connect to Ray cluster
ray.init(address="ray://<gpu-host>:10001")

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

print("\n🎮 GPU Check:")
result = ray.get(check_gpu.remote())
for k, v in result.items():
    print(f"  {k}: {v}")

ray.shutdown()
print("\n✅ Cluster test complete!")
EOF

chmod +x test-ray-cluster.py

# Cleanup
rm /tmp/ray-final.yml
