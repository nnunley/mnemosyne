#!/usr/bin/env bash
# Deploy to remote MicroK8s cluster

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying to remote MicroK8s cluster"
echo "====================================="
echo ""

# Option 1: Deploy via SSH
echo "📦 Deploying via SSH to Linux workstation..."
echo ""

# Create deployment script
cat > /tmp/deploy-on-remote.sh << 'EOF'
#!/bin/bash
set -e

# Apply kustomize
cd ~/development/diffusion_model
kubectl apply -k kustomize/base

# Wait for namespace
kubectl wait --for=condition=established namespace/ray-cluster --timeout=30s

# Check deployment
echo ""
echo "📊 Deployment status:"
kubectl get all -n ray-cluster

# Wait for ray-head to be ready
echo ""
echo "⏳ Waiting for Ray head pod..."
kubectl wait --for=condition=ready pod -l app=ray-head -n ray-cluster --timeout=300s || {
    echo "Ray head not ready. Checking events..."
    kubectl get events -n ray-cluster --sort-by='.lastTimestamp' | tail -10
}
EOF

# Copy and execute
scp /tmp/deploy-on-remote.sh "${LINUX_SSH}:/tmp/"
ssh "${LINUX_SSH}" "chmod +x /tmp/deploy-on-remote.sh && /tmp/deploy-on-remote.sh"

# Cleanup
rm -f /tmp/deploy-on-remote.sh

echo ""
echo "✅ Deployment complete!"
echo ""
echo "📊 Access services:"
echo "  - Ray Dashboard: http://${LINUX_HOST}:${RAY_DASHBOARD_PORT}"
echo "  - Ray Client: ray://${LINUX_HOST}:${RAY_CLIENT_PORT}"
echo ""
echo "🔍 To check status:"
echo "  ssh ${LINUX_SSH} 'kubectl get pods -n ray-cluster'"
echo "  ssh ${LINUX_SSH} 'kubectl logs -n ray-cluster -l app=ray-head'"
