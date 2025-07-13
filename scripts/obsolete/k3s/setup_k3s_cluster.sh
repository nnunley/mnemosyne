#!/bin/bash
# Set up K3s Kubernetes cluster on NAS + Workstation

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}🚀 Setting up K3s Kubernetes Cluster${NC}"
echo "======================================="
echo "NAS (as6604t-b9cb): Control plane (master)"
echo "Workstation (<gpu-host>): Worker node with GPUs"
echo ""

# Configuration
NAS_HOST="as6604t-b9cb"
NAS_USER="norman"
WORKER_HOST="<gpu-host>"
WORKER_USER="ndn"
CLUSTER_TOKEN=$(openssl rand -hex 32)

echo -e "${BLUE}1️⃣ Installing K3s on NAS (Control Plane)${NC}"

# Install K3s on NAS
ssh "$NAS_USER@$NAS_HOST" "
    curl -sfL https://get.k3s.io | sh -s - server \
        --token='$CLUSTER_TOKEN' \
        --bind-address=0.0.0.0 \
        --node-external-ip=\$(hostname -I | awk '{print \$1}') \
        --disable=traefik \
        --disable=servicelb \
        --disable-cloud-controller \
        --kubelet-arg='feature-gates=DevicePlugins=true' \
        --write-kubeconfig-mode=644
"

echo -e "${GREEN}✅${NC} K3s control plane installed on NAS"

# Get the kubeconfig
echo -e "${BLUE}2️⃣ Copying kubeconfig${NC}"
mkdir -p ~/.kube
scp "$NAS_USER@$NAS_HOST":/etc/rancher/k3s/k3s.yaml ~/.kube/config
sed -i.bak "s/127.0.0.1/$NAS_HOST/g" ~/.kube/config
chmod 600 ~/.kube/config

echo -e "${GREEN}✅${NC} Kubeconfig copied and configured"

# Install kubectl if not present
if ! command -v kubectl &> /dev/null; then
    echo -e "${BLUE}Installing kubectl...${NC}"
    curl -LO "https://dl.k8s.io/release/\$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/darwin/amd64/kubectl"
    chmod +x kubectl
    sudo mv kubectl /usr/local/bin/
fi

# Wait for control plane to be ready
echo -e "${BLUE}3️⃣ Waiting for control plane to be ready${NC}"
for i in {1..30}; do
    if kubectl get nodes &>/dev/null; then
        echo -e "${GREEN}✅${NC} Control plane is ready"
        break
    fi
    echo "Waiting... ($i/30)"
    sleep 10
done

# Install K3s on workstation (worker node)
echo -e "${BLUE}4️⃣ Installing K3s on Workstation (Worker)${NC}"

ssh "$WORKER_USER@$WORKER_HOST" "
    curl -sfL https://get.k3s.io | K3S_URL=https://$NAS_HOST:6443 K3S_TOKEN='$CLUSTER_TOKEN' sh -s - agent \
        --kubelet-arg='feature-gates=DevicePlugins=true' \
        --node-label='nvidia.com/gpu=true' \
        --node-label='node.kubernetes.io/instance-type=gpu-worker'
"

echo -e "${GREEN}✅${NC} Worker node joined cluster"

# Wait for nodes to be ready
echo -e "${BLUE}5️⃣ Waiting for all nodes to be ready${NC}"
for i in {1..30}; do
    READY_NODES=\$(kubectl get nodes --no-headers | grep -c " Ready ")
    if [ "\$READY_NODES" -eq 2 ]; then
        echo -e "${GREEN}✅${NC} All nodes are ready"
        break
    fi
    echo "Waiting for nodes... (\$READY_NODES/2 ready)"
    sleep 10
done

# Install NVIDIA device plugin
echo -e "${BLUE}6️⃣ Installing NVIDIA GPU Device Plugin${NC}"

cat > nvidia-device-plugin.yaml << 'EOF'
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: nvidia-device-plugin-daemonset
  namespace: kube-system
spec:
  selector:
    matchLabels:
      name: nvidia-device-plugin-ds
  updateStrategy:
    type: RollingUpdate
  template:
    metadata:
      labels:
        name: nvidia-device-plugin-ds
    spec:
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      nodeSelector:
        nvidia.com/gpu: "true"
      priorityClassName: "system-node-critical"
      containers:
      - image: nvcr.io/nvidia/k8s-device-plugin:v0.15.0
        name: nvidia-device-plugin-ctr
        args: ["--fail-on-init-error=false"]
        securityContext:
          allowPrivilegeEscalation: false
          capabilities:
            drop: ["ALL"]
        volumeMounts:
          - name: device-plugin
            mountPath: /var/lib/kubelet/device-plugins
      volumes:
        - name: device-plugin
          hostPath:
            path: /var/lib/kubelet/device-plugins
      restartPolicy: Always
EOF

kubectl apply -f nvidia-device-plugin.yaml
rm nvidia-device-plugin.yaml

# Install MinIO operator
echo -e "${BLUE}7️⃣ Installing MinIO Operator${NC}"

kubectl apply -f https://raw.githubusercontent.com/minio/operator/master/resources/base/crds.yaml
kubectl apply -f https://raw.githubusercontent.com/minio/operator/master/resources/base/namespace.yaml
kubectl apply -f https://raw.githubusercontent.com/minio/operator/master/resources/base

# Install Ray operator
echo -e "${BLUE}8️⃣ Installing Ray Operator${NC}"

kubectl create -k "github.com/ray-project/kuberay/manifests/cluster-scope-resources?ref=v1.1.1&timeout=90s"
kubectl apply -k "github.com/ray-project/kuberay/manifests/base?ref=v1.1.1&timeout=90s"

# Create namespace for our workloads
kubectl create namespace sedd-training || true

# Show cluster status
echo ""
echo -e "${GREEN}✅ K3s Cluster Setup Complete!${NC}"
echo ""
echo -e "${BLUE}📊 Cluster Status:${NC}"
kubectl get nodes -o wide

echo ""
echo -e "${BLUE}🎮 GPU Resources:${NC}"
kubectl describe nodes | grep -A 5 "nvidia.com/gpu" || echo "GPU plugin still initializing..."

echo ""
echo -e "${BLUE}📋 Next Steps:${NC}"
echo "1. Deploy training workloads:"
echo "   kubectl apply -f k8s/sedd-training.yaml"
echo ""
echo "2. Access services:"
echo "   kubectl port-forward -n sedd-training svc/ray-head 8265:8265"
echo ""
echo "3. Monitor cluster:"
echo "   kubectl get pods -A"
echo "   kubectl top nodes"
echo ""
echo -e "${BLUE}💾 Kubeconfig saved to: ~/.kube/config${NC}"
