#!/bin/bash
# Deploy Ray head node on workstation

WORKER_HOST=${1:-<gpu-host>}
SSH_USER=${2:-ndn}

echo "🎯 Deploying Ray Head Node on Workstation"
echo "========================================"
echo "Host: $WORKER_HOST"
echo ""

# Create docker-compose for Ray head + worker
cat > /tmp/ray-cluster-compose.yml << 'EOF'
version: '3.8'

services:
  ray-head:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-head
    hostname: ray-head
    environment:
      - RAY_HEAD_PORT=10001
      - RAY_DASHBOARD_PORT=8265
    ports:
      - "10001:10001"
      - "8265:8265"
    command: ["ray", "start", "--head", "--port=10001", "--dashboard-port=8265", "--dashboard-host=0.0.0.0", "--block"]
    restart: unless-stopped

  ray-worker:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-worker
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=all
      - RAY_ADDRESS=ray://ray-head:10001
    depends_on:
      - ray-head
    links:
      - ray-head
    restart: unless-stopped
    command: ["ray", "start", "--address=ray-head:10001", "--num-gpus=2", "--block"]
EOF

echo "📤 Copying configuration to workstation..."
scp /tmp/ray-cluster-compose.yml "$SSH_USER@$WORKER_HOST":~/

echo "🛑 Stopping existing Ray worker..."
ssh "$SSH_USER@$WORKER_HOST" "docker stop sedd-ray-worker 2>/dev/null || true"
ssh "$SSH_USER@$WORKER_HOST" "docker rm sedd-ray-worker 2>/dev/null || true"

echo "🚀 Starting Ray cluster (head + worker)..."
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f ray-cluster-compose.yml up -d"

echo "⏳ Waiting for cluster to initialize..."
sleep 15

echo ""
echo "📊 Checking Ray cluster status..."
ssh "$SSH_USER@$WORKER_HOST" "docker exec sedd-ray-head ray status" || echo "Status check failed"

echo ""
echo "✅ Ray cluster deployed!"
echo ""
echo "🎯 Access Points:"
echo "• Ray Dashboard: http://$WORKER_HOST:8265"
echo "• Ray Head API: ray://$WORKER_HOST:10001"
echo ""
echo "📦 Storage Services:"
echo "• MinIO Console: http://as6604t-b9cb:9001"
echo "• MinIO S3 API: http://as6604t-b9cb:9000"
echo ""

# Cleanup
rm /tmp/ray-cluster-compose.yml
