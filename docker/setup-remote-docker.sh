#!/bin/bash
# Setup Docker contexts for remote host management

set -e

echo "🐳 Setting up Docker remote contexts..."

# Configuration from .env
source .env 2>/dev/null || true

WORKER_HOST=${WORKER_HOSTNAMES:-<gpu-host>}
NAS_HOST=${NAS_HOSTNAME:-as6604t-b9cb}
SSH_USER=${SSH_USER:-ndn}

# Create Docker contexts for remote hosts
echo "📡 Creating Docker context for workstation ($WORKER_HOST)..."
docker context create workstation \
    --docker "host=ssh://${SSH_USER}@${WORKER_HOST}" \
    --description "Workstation with GPUs"

echo "📡 Creating Docker context for NAS ($NAS_HOST)..."
docker context create nas \
    --docker "host=ssh://admin@${NAS_HOST}" \
    --description "NAS storage server"

# List available contexts
echo "✅ Available Docker contexts:"
docker context ls

echo ""
echo "🎯 Usage examples:"
echo "# Use workstation Docker:"
echo "docker --context workstation ps"
echo ""
echo "# Use NAS Docker:"
echo "docker --context nas ps"
echo ""
echo "# Deploy to workstation:"
echo "docker --context workstation compose up -d"
echo ""
echo "# Deploy to NAS:"
echo "docker --context nas compose -f docker/docker-compose.storage.yml up -d"
