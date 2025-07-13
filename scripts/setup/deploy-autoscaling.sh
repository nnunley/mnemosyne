#!/usr/bin/env bash
# Deploy Ray cluster with autoscaling enabled

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Deploying Ray cluster with autoscaling"
echo "========================================"
echo ""
echo "📋 Configuration:"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Namespace: ${RAY_NAMESPACE}"
echo "  - Autoscaling: Enabled"
echo ""

# Set kubeconfig
export KUBECONFIG=~/.kube/microk8s-config

# Step 1: Install KubeRay operator
echo "1️⃣ Installing KubeRay operator..."
kubectl apply -f kustomize/base/kuberay-operator.yaml

# Wait for operator to be ready
echo "⏳ Waiting for KubeRay operator to be ready..."
kubectl wait --for=condition=available deployment/kuberay-operator -n kuberay-system --timeout=120s

# Step 2: Deploy base resources (Redis, ConfigMaps)
echo ""
echo "2️⃣ Deploying base resources..."
kubectl apply -f kustomize/base/redis-deployment.yaml
kubectl apply -f kustomize/base/redis-service.yaml
kubectl apply -f kustomize/base/configmap-env.yaml

# Step 3: Deploy autoscaling Ray cluster
echo ""
echo "3️⃣ Deploying autoscaling Ray cluster..."
kubectl apply -k kustomize/overlays/autoscaling

# Step 4: Wait for cluster to be ready
echo ""
echo "4️⃣ Waiting for Ray cluster to be ready..."
kubectl wait --for=condition=ready raycluster/sedd-ray-cluster -n ${RAY_NAMESPACE} --timeout=300s

# Step 5: Verify deployment
echo ""
echo "5️⃣ Verifying deployment..."
kubectl get raycluster -n ${RAY_NAMESPACE}
kubectl get pods -n ${RAY_NAMESPACE}

# Step 6: Show access information
echo ""
echo "✅ Ray cluster with autoscaling deployed successfully!"
echo ""
echo "📊 Access Points:"
echo "  - Ray Dashboard: http://${LINUX_HOST}:${RAY_DASHBOARD_PORT}"
echo "  - Ray Client: ray://${LINUX_HOST}:${RAY_CLIENT_PORT}"
echo "  - Redis: ${REDIS_ENDPOINT}"
echo "  - MinIO: http://${MINIO_ENDPOINT}"
echo ""
echo "🔧 Monitoring Commands:"
echo "  - Watch autoscaling: kubectl get pods -n ${RAY_NAMESPACE} -w"
echo "  - Check Ray status: kubectl exec -n ${RAY_NAMESPACE} \$(kubectl get pods -n ${RAY_NAMESPACE} -l ray.io/node-type=head -o name) -- ray status"
echo "  - View operator logs: kubectl logs -n kuberay-system -l app=kuberay-operator -f"
echo ""
echo "🎯 Autoscaling Configuration:"
echo "  - GPU Workers: 0-5 replicas (RTX 3090)"
echo "  - CPU Workers: 0-10 replicas (4 CPU each)"
echo "  - Memory Workers: 0-3 replicas (32GB each)"
echo "  - Idle timeout: 60 seconds"
