#!/usr/bin/env bash
# Complete deployment using ONLY img - no Docker daemon required

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🚀 Full Deployment Pipeline (Docker-free)"
echo "========================================"
echo ""
echo "📋 Configuration:"
echo "  - Linux Host: ${LINUX_HOST}"
echo "  - Registry: ${REGISTRY_URL}"
echo "  - Namespace: ${RAY_NAMESPACE}"
echo ""

# Step 1: Check prerequisites
echo "1️⃣ Checking prerequisites..."

# Check kubectl
if ! kubectl version --client &>/dev/null; then
    echo "❌ kubectl not found"
    exit 1
fi
echo "✅ kubectl available"

# Check kubeconfig
export KUBECONFIG=~/.kube/microk8s-config
if ! kubectl get nodes &>/dev/null; then
    echo "❌ Cannot connect to cluster. Check KUBECONFIG"
    exit 1
fi
echo "✅ Connected to cluster"

# Check img on remote
echo ""
echo "🔍 Checking img installation..."
if ! ssh "${LINUX_SSH}" "~/.local/bin/img version" &>/dev/null; then
    echo "❌ img not installed. Installing..."
    ssh "${LINUX_SSH}" bash << 'EOF'
mkdir -p ~/.local/bin
wget -q https://github.com/genuinetools/img/releases/download/v0.5.11/img-linux-amd64 -O ~/.local/bin/img
chmod +x ~/.local/bin/img
EOF
    echo "✅ img installed"
else
    echo "✅ img already installed"
fi

# Step 2: Check registry
echo ""
echo "2️⃣ Checking MicroK8s registry..."
if ! kubectl get pod -n container-registry | grep -q Running; then
    echo "⚠️  Registry not running. Checking..."
    kubectl get pod -n container-registry
else
    echo "✅ Registry is running"
fi

# Test registry access
if curl -s "http://${REGISTRY_URL}/v2/" >/dev/null; then
    echo "✅ Registry accessible at ${REGISTRY_URL}"
else
    echo "⚠️  Registry not accessible from Mac"
fi

# Step 3: Build and push
echo ""
echo "3️⃣ Building and pushing image..."
./scripts/setup/build-push-img-only.sh

# Step 4: Deploy
echo ""
echo "4️⃣ Deploying to Kubernetes..."
./scripts/setup/deploy-img-only.sh
