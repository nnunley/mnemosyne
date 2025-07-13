#!/bin/bash
# Simple Ray deployment with non-conflicting ports

WORKER_HOST=${1:-<gpu-host>}
SSH_USER=${2:-ndn}

echo "🚀 Simple Ray Cluster Deployment"
echo "================================"

# Clean up first
echo "🧹 Cleaning up..."
ssh "$SSH_USER@$WORKER_HOST" "docker rm -f sedd-ray-head sedd-ray-worker 2>/dev/null || true"

# Create simple compose with standard Ray ports
cat > /tmp/ray-simple.yml << 'EOF'
version: '3.8'

services:
  ray-cluster:
    image: rayproject/ray:latest-gpu
    container_name: sedd-ray-cluster
    hostname: ray-cluster
    runtime: nvidia
    ports:
      - "10001:10001"    # Ray port
      - "8265:8265"      # Dashboard
    environment:
      - CUDA_VISIBLE_DEVICES=all
    command: >
      bash -c "
        ray start --head --port=10001 --dashboard-port=8265 --dashboard-host=0.0.0.0 --num-gpus=2 --block
      "
    restart: unless-stopped
EOF

echo "📤 Deploying..."
scp /tmp/ray-simple.yml "$SSH_USER@$WORKER_HOST":~/
ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f ray-simple.yml up -d"

echo "⏳ Waiting for startup (10s)..."
sleep 10

echo ""
echo "✅ Deployment Complete!"
echo ""
echo "📊 Final Architecture:"
echo ""
echo "┌─────────────────────────────────────┐"
echo "│         SEDD Training Stack         │"
echo "├─────────────────────────────────────┤"
echo "│  NAS (as6604t-b9cb)                │"
echo "│  ├─ MinIO S3 Storage (port 9000)   │"
echo "│  ├─ MinIO Console (port 9001)      │"
echo "│  └─ Redis Cache (port 6379)        │"
echo "├─────────────────────────────────────┤"
echo "│  Workstation (<gpu-host>)           │"
echo "│  └─ Ray Cluster                    │"
echo "│      ├─ Head + Workers             │"
echo "│      ├─ 2x GPUs (4070Ti + 3090)   │"
echo "│      ├─ Dashboard (port 8265)      │"
echo "│      └─ API (port 10001)          │"
echo "└─────────────────────────────────────┘"
echo ""
echo "🔗 Access URLs:"
echo "• Ray Dashboard: http://$WORKER_HOST:8265"
echo "• MinIO Console: http://as6604t-b9cb:9001"
echo ""

# Create final summary
cat > deployment-complete.md << 'EOF'
# SEDD Distributed Training Deployment Complete

## Architecture Overview

### Storage Layer (NAS: as6604t-b9cb)
- **MinIO S3**: Port 9000 (API) / 9001 (Console)
  - Credentials: <MINIO_KEY>/<MINIO_KEY>
  - Buckets: datasets, checkpoints, models
- **Redis**: Port 6379 (caching & metadata)

### Compute Layer (Workstation: <gpu-host>)
- **Ray Cluster**: All-in-one container
  - 2x GPUs (RTX 4070 Ti + RTX 3090)
  - Dashboard: http://<gpu-host>:8265
  - API: ray://<gpu-host>:10001

## Quick Start

### Test Cluster
```bash
python test-ray-cluster.py
```

### Start Training
```python
import ray
ray.init("ray://<gpu-host>:10001")
# Your training code here
```

### Access Data
```python
import boto3
s3 = boto3.client('s3',
    endpoint_url='http://as6604t-b9cb:9000',
    aws_access_key_id='<MINIO_KEY>',
    aws_secret_access_key='<MINIO_KEY>'
)
```

## Management Commands

```bash
# Check status
ssh <user>@<gpu-host> "docker ps"
ssh <user>@as6604t-b9cb "docker ps"

# View logs
ssh <user>@<gpu-host> "docker logs sedd-ray-cluster"

# Stop services
ssh <user>@<gpu-host> "docker stop sedd-ray-cluster"
ssh <user>@as6604t-b9cb "docker-compose -f storage-compose.yml down"
```
EOF

rm /tmp/ray-simple.yml

echo "📝 Summary saved to: deployment-complete.md"
