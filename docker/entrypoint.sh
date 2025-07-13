#!/bin/bash
set -e

# SEDD Training Container Entrypoint
echo "🤖 SEDD + SmolLM3 Training Container Starting..."

# Load environment variables from mounted .env file
if [ -f "/workspace/.env" ]; then
    echo "📝 Loading environment from .env file..."
    export $(grep -v '^#' /workspace/.env | xargs)
fi

# Check GPU availability
echo "🎮 Checking GPU availability..."
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits || {
    echo "⚠️  Warning: No NVIDIA GPUs detected"
}

# Initialize Ray based on role
RAY_ROLE=${RAY_ROLE:-head}
HEAD_NODE_IP=${HEAD_NODE_IP:-auto}
RAY_HEAD_PORT=${RAY_HEAD_PORT:-10001}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-8265}

echo "🔗 Ray Role: $RAY_ROLE"

if [ "$RAY_ROLE" == "head" ]; then
    echo "🎯 Starting Ray Head Node..."
    exec ray start \
        --head \
        --port=$RAY_HEAD_PORT \
        --dashboard-port=$RAY_DASHBOARD_PORT \
        --dashboard-host=0.0.0.0 \
        --include-dashboard=true \
        --object-store-memory=2000000000 \
        --resources='{"coordinator": 1}' \
        --block

elif [ "$RAY_ROLE" == "worker" ]; then
    echo "⚙️  Starting Ray Worker Node..."

    # Wait for head node to be ready
    echo "🔍 Waiting for head node at $HEAD_NODE_IP:$RAY_HEAD_PORT..."
    timeout 300 bash -c "until nc -z $HEAD_NODE_IP $RAY_HEAD_PORT; do sleep 2; done" || {
        echo "❌ Failed to connect to head node"
        exit 1
    }

    # Get GPU count
    GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits || echo "0")

    exec ray start \
        --address="$HEAD_NODE_IP:$RAY_HEAD_PORT" \
        --resources="{\"trainer\": 1, \"GPU\": $GPU_COUNT}" \
        --block

elif [ "$RAY_ROLE" == "train" ]; then
    echo "🏋️  Starting Training..."
    cd /workspace
    exec python train_distributed.py "$@"

else
    echo "🐚 Starting interactive shell..."
    exec "$@"
fi
