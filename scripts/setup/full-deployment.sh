#!/usr/bin/env bash
# Complete end-to-end deployment using img, MicroK8s registry, and environment variables

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Full Deployment Pipeline"
echo "=========================="
echo ""
echo "📋 Configuration:"
echo "  - Linux Host: ${LINUX_HOST}"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Namespace: ${RAY_NAMESPACE}"
echo ""

# Step 1: Check MicroK8s registry
echo "1️⃣ Checking MicroK8s registry..."
ssh "${LINUX_SSH}" "microk8s status | grep -E 'registry|enabled' || true"

# Enable registry if not enabled
ssh "${LINUX_SSH}" bash << 'EOF'
if ! microk8s status | grep -q "registry.*enabled"; then
    echo "📦 Enabling MicroK8s registry..."
    sudo microk8s enable registry
    sleep 10
fi

echo "✅ Registry status:"
microk8s status | grep registry
EOF

# Step 2: Build and push image
echo ""
echo "2️⃣ Building and pushing image with img..."
./scripts/setup/build-and-push-with-img.sh

# Step 3: Verify image in registry
echo ""
echo "3️⃣ Verifying image in registry..."
curl -s "http://${REGISTRY_URL}/v2/_catalog" | jq . || echo "Registry catalog check failed"
curl -s "http://${REGISTRY_URL}/v2/sedd-ray-worker/tags/list" | jq . || echo "Image tags check failed"

# Step 4: Deploy to Kubernetes
echo ""
echo "4️⃣ Deploying to Kubernetes..."
./scripts/setup/deploy-with-env.sh

# Step 5: Wait for pods to be ready
echo ""
echo "5️⃣ Waiting for pods to be ready..."
kubectl wait --for=condition=ready pod -l app=ray-head -n ${RAY_NAMESPACE} --timeout=300s || {
    echo "⚠️  Ray head pod not ready. Checking status..."
    kubectl get pods -n ${RAY_NAMESPACE}
    kubectl describe pod -l app=ray-head -n ${RAY_NAMESPACE} | tail -20
}

# Step 6: Check deployment
echo ""
echo "6️⃣ Checking deployment status..."
kubectl get all -n ${RAY_NAMESPACE}

# Step 7: Test Ray connection
echo ""
echo "7️⃣ Testing Ray connection..."
python3 << PYTHON_EOF
import ray
try:
    ray.init("${RAY_CLIENT_URL}")
    print("✅ Ray connection successful!")
    print(f"Available resources: {ray.cluster_resources()}")
    ray.shutdown()
except Exception as e:
    print(f"❌ Ray connection failed: {e}")
PYTHON_EOF

echo ""
echo "🎉 Deployment complete!"
echo ""
echo "📊 Access points:"
echo "  - Ray Dashboard: ${RAY_DASHBOARD_URL}"
echo "  - Ray Client: ${RAY_CLIENT_URL}"
echo "  - Redis: ${REDIS_ENDPOINT}"
echo "  - MinIO: http://${MINIO_ENDPOINT}"
