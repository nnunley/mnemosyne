#!/usr/bin/env bash
# Deploy production Ray cluster using Kustomize

set -e

# Load cluster configuration
source "$(dirname "$0")/../.env.cluster"

echo "🚀 Deploying Production Ray Cluster (Kustomize)"
echo "=============================================="
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Ensure namespace exists
kubectl create namespace ray-cluster --dry-run=client -o yaml | kubectl apply -f -

echo "📦 Building Kustomize configuration..."
kustomize build kustomize/overlays/prod > /tmp/production-ray.yaml

echo "📋 Reviewing configuration..."
echo "Resources to be deployed:"
kubectl apply -f /tmp/production-ray.yaml --dry-run=client | grep -E "^(namespace|configmap|raycluster|service|persistentvolumeclaim)" || true

echo ""
read -p "🤔 Deploy production Ray cluster? (y/N): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ Deployment cancelled"
    exit 1
fi

echo ""
echo "🚀 Deploying production Ray cluster..."
kubectl apply -f /tmp/production-ray.yaml

echo ""
echo "⏳ Waiting for Ray cluster to be ready..."
sleep 15

echo ""
echo "📊 Ray cluster status:"
kubectl get raycluster -n ray-cluster production-ray-cluster || echo "Cluster starting..."
kubectl get pods -n ray-cluster -l ray.io/cluster=production-ray-cluster || echo "Pods starting..."
kubectl get services -n ray-cluster production-ray-head || echo "Service starting..."

echo ""
echo "✅ Production Ray cluster deployment completed!"
echo ""
echo "📈 Access URLs:"
echo "   - Dashboard: http://${LINUX_HOST}:30268"
echo "   - Client: ray://${LINUX_HOST}:30004"
echo "   - GCS: ${LINUX_HOST}:30380"
echo ""
echo "📝 Environment variables:"
echo "   export RAY_CLIENT_URL=ray://${LINUX_HOST}:30004"
echo "   export RAY_DASHBOARD_URL=http://${LINUX_HOST}:30268"
echo ""
echo "🔧 Quick status check:"
echo "   kubectl get pods -n ray-cluster"
echo "   kubectl logs -n ray-cluster -l ray.io/node-type=head"
echo ""
echo "🧹 Cleanup (if needed):"
echo "   kubectl delete -f /tmp/production-ray.yaml"
