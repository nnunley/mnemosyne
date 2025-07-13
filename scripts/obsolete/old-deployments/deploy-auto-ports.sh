#!/bin/bash
# Deploy with automatic port allocation

WORKER_HOST=${1:-<gpu-host>}
SSH_USER=${2:-ndn}

echo "🚀 Deploying Ray Cluster with Auto Port Allocation"
echo "================================================"

# Create compose file with auto port allocation
cat > /tmp/ray-auto-ports.yml << 'EOF'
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
      - "10001"     # Auto-assign host port
      - "8265"      # Auto-assign host port
    runtime: nvidia
    command: ["ray", "start", "--head", "--port=10001", "--dashboard-port=8265", "--dashboard-host=0.0.0.0", "--num-gpus=1", "--block"]
    restart: unless-stopped

  ray-worker:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-worker-2
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=1
      - RAY_ADDRESS=ray://ray-head:10001
    depends_on:
      - ray-head
    links:
      - ray-head
    restart: unless-stopped
    command: ["ray", "start", "--address=ray-head:10001", "--num-gpus=1", "--block"]
EOF

echo "📤 Deploying to workstation..."
scp /tmp/ray-auto-ports.yml "$SSH_USER@$WORKER_HOST":~/

echo "🔄 Starting services..."
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f ray-auto-ports.yml up -d"

echo "⏳ Waiting for services to start..."
sleep 10

# Get the actual ports assigned
echo ""
echo "🔍 Finding assigned ports..."
RAY_PORT=$(ssh "$SSH_USER@$WORKER_HOST" "docker port sedd-ray-head 10001 | cut -d: -f2")
DASHBOARD_PORT=$(ssh "$SSH_USER@$WORKER_HOST" "docker port sedd-ray-head 8265 | cut -d: -f2")

echo ""
echo "✅ Deployment Complete!"
echo ""
echo "🎯 Service Endpoints (auto-assigned ports):"
echo "• Ray Dashboard: http://$WORKER_HOST:$DASHBOARD_PORT"
echo "• Ray API: ray://$WORKER_HOST:$RAY_PORT"
echo "• MinIO Console: http://as6604t-b9cb:9001"
echo "• MinIO S3: http://as6604t-b9cb:9000"
echo ""

# Save port info for later use
cat > ray-ports.env << EOF
RAY_HEAD_PORT=$RAY_PORT
RAY_DASHBOARD_PORT=$DASHBOARD_PORT
RAY_ADDRESS=ray://$WORKER_HOST:$RAY_PORT
EOF

echo "💾 Port configuration saved to: ray-ports.env"

# Cleanup
rm /tmp/ray-auto-ports.yml
