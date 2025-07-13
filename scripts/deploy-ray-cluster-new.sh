#!/bin/bash
# Deploy Ray cluster for Mnemosyne distributed training

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}🚀 Deploying Mnemosyne Ray Cluster${NC}"
echo "================================"

# Set KUBECONFIG
export KUBECONFIG=~/.kube/config-microk8s

# Check if kubectl is available
if ! command -v kubectl &> /dev/null; then
    echo -e "${RED}❌ kubectl not found. Please install kubectl first.${NC}"
    exit 1
fi

# Check cluster connectivity
echo -e "${YELLOW}📡 Checking cluster connectivity...${NC}"
if ! kubectl get nodes &> /dev/null; then
    echo -e "${RED}❌ Cannot connect to Kubernetes cluster. Check KUBECONFIG.${NC}"
    exit 1
fi

# Create namespace if it doesn't exist
echo -e "${YELLOW}📦 Creating ray-cluster namespace...${NC}"
kubectl create namespace ray-cluster --dry-run=client -o yaml | kubectl apply -f -

# Check if KubeRay operator is installed
echo -e "${YELLOW}🔍 Checking KubeRay operator...${NC}"
if ! kubectl get deployment -n kuberay-system kuberay-operator &> /dev/null; then
    echo -e "${RED}❌ KubeRay operator not found. Installing...${NC}"

    # Install KubeRay operator
    helm repo add kuberay https://ray-project.github.io/kuberay-helm/
    helm repo update
    helm install kuberay-operator kuberay/kuberay-operator \
        --namespace kuberay-system \
        --create-namespace \
        --version 1.0.0

    # Wait for operator to be ready
    kubectl wait --for=condition=available --timeout=300s \
        deployment/kuberay-operator -n kuberay-system
fi

# Deploy Ray cluster
echo -e "${YELLOW}🚀 Deploying Ray cluster...${NC}"
kubectl apply -f k8s/ray-cluster-mnemosyne.yaml

# Wait for Ray head to be ready
echo -e "${YELLOW}⏳ Waiting for Ray head pod to be ready...${NC}"
kubectl wait --for=condition=ready pod \
    -l ray.io/cluster=mnemosyne-ray-cluster,ray.io/node-type=head \
    -n ray-cluster \
    --timeout=300s

# Get Ray head service info
echo -e "${GREEN}✅ Ray cluster deployed successfully!${NC}"
echo ""
echo "📊 Ray Dashboard:"
RAY_DASHBOARD_PORT=$(kubectl get svc -n ray-cluster mnemosyne-ray-cluster-head-svc -o jsonpath='{.spec.ports[?(@.name=="dashboard")].nodePort}')
echo "   http://<gpu-host>:${RAY_DASHBOARD_PORT}"
echo ""
echo "🔌 Ray Client Port:"
RAY_CLIENT_PORT=$(kubectl get svc -n ray-cluster mnemosyne-ray-cluster-head-svc -o jsonpath='{.spec.ports[?(@.name=="client")].nodePort}')
echo "   ray://<gpu-host>:${RAY_CLIENT_PORT}"
echo ""

# Show cluster status
echo "📈 Cluster Status:"
kubectl get raycluster -n ray-cluster
echo ""
kubectl get pods -n ray-cluster -l ray.io/cluster=mnemosyne-ray-cluster

# Save connection info to .env.cluster
echo -e "${YELLOW}💾 Saving connection info to .env.cluster...${NC}"
cat >> .env.cluster << EOF

# Ray Cluster Connection (Updated $(date))
RAY_ADDRESS=ray://<gpu-host>:${RAY_CLIENT_PORT}
RAY_DASHBOARD_URL=http://<gpu-host>:${RAY_DASHBOARD_PORT}
RAY_NAMESPACE=ray-cluster
EOF

echo -e "${GREEN}✅ Ray cluster is ready for Mnemosyne training!${NC}"
echo ""
echo "To connect from Python:"
echo "  import ray"
echo "  ray.init(address='ray://<gpu-host>:${RAY_CLIENT_PORT}')"
echo ""
echo "To submit a job:"
echo "  python scripts/train-mnemosyne-ray-hpo.py --ray-address ray://<gpu-host>:${RAY_CLIENT_PORT}"
