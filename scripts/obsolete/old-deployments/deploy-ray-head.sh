#!/bin/bash
# Deploy Ray head node locally

echo "🎯 Deploying Ray Head Node"
echo "========================"

# Check if Docker is available locally
if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
    echo "❌ Docker not available locally"
    echo "You'll need to deploy the Ray head on another machine with Docker"
    exit 1
fi

# Create a simple docker-compose for just the Ray head
cat > /tmp/ray-head-compose.yml << 'EOF'
version: '3.8'

services:
  ray-head:
    image: rayproject/ray:latest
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
EOF

echo "📥 Starting Ray head node..."
docker-compose -f /tmp/ray-head-compose.yml up -d

# Wait for it to start
sleep 5

# Check status
if docker ps | grep -q sedd-ray-head; then
    echo "✅ Ray head node started successfully!"
    echo ""
    echo "📊 Ray Dashboard: http://localhost:8265"
    echo ""

    # Now we need to connect the worker to this head node
    echo "🔗 Updating worker to connect to head node..."

    # Get the host IP that the worker can reach
    HOST_IP=$(ifconfig | grep -E "inet " | grep -v 127.0.0.1 | awk '{print $2}' | head -1)
    echo "   Head node IP: $HOST_IP"

    # Update worker configuration
    cat > /tmp/worker-update.yml << EOF
version: '3.8'

services:
  ray-worker:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-worker
    runtime: nvidia
    environment:
      - CUDA_VISIBLE_DEVICES=all
      - RAY_ADDRESS=ray://${HOST_IP}:10001
    network_mode: host
    restart: unless-stopped
    command: ["ray", "start", "--address=${HOST_IP}:10001", "--num-gpus=2", "--block"]
EOF

    echo "🔄 Restarting worker with new configuration..."
    scp /tmp/worker-update.yml <user>@<gpu-host>:~/worker-compose.yml
    ssh <user>@<gpu-host> "docker-compose -f worker-compose.yml down && docker-compose -f worker-compose.yml up -d"

    # Wait and check cluster
    echo "⏳ Waiting for cluster to form..."
    sleep 10

    echo ""
    echo "📊 Ray Cluster Status:"
    docker exec sedd-ray-head ray status || echo "Could not get status"

    # Cleanup
    rm /tmp/ray-head-compose.yml /tmp/worker-update.yml

    echo ""
    echo "✅ Deployment complete!"
    echo ""
    echo "🎯 Summary:"
    echo "• Storage: MinIO + Redis on as6604t-b9cb"
    echo "• Ray Head: Running locally on port 10001"
    echo "• Ray Worker: Running on <gpu-host> with 2 GPUs"
    echo "• Dashboard: http://localhost:8265"
else
    echo "❌ Failed to start Ray head node"
    exit 1
fi
