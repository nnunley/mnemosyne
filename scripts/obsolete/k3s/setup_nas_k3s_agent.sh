#!/usr/bin/env bash
# Setup K3s agent on NAS using Docker

echo "🚀 Setting up K3s Agent on NAS via Docker"
echo "=========================================="
echo ""

# First, we need a K3s server. Since MicroK8s is already running,
# let's create a K3s cluster instead and migrate workloads

echo "1. Installing K3s server on workstation (replacing MicroK8s for multi-node support)..."
ssh <user>@<gpu-host> "
    echo 'Installing K3s on workstation...'
    curl -sfL https://get.k3s.io | sh -s - server \
        --disable traefik \
        --disable servicelb \
        --write-kubeconfig-mode 644 \
        --node-label 'node-role=compute' \
        --node-label 'gpu=true' \
        --node-label 'gpu.count=2'

    echo 'Waiting for K3s to start...'
    sleep 20

    echo 'Getting node token...'
    sudo cat /var/lib/rancher/k3s/server/node-token
"

echo ""
echo "2. Getting K3s server details..."
SERVER_IP="<gpu-host>"
NODE_TOKEN=$(ssh <user>@<gpu-host> "sudo cat /var/lib/rancher/k3s/server/node-token")

echo "Server IP: $SERVER_IP"
echo "Token: ${NODE_TOKEN:0:20}..."

echo ""
echo "3. Running K3s agent on NAS via Docker..."
ssh <user>@as6604t-b9cb "
    echo 'Stopping any existing k3s-agent...'
    docker stop k3s-agent 2>/dev/null || true
    docker rm k3s-agent 2>/dev/null || true

    echo 'Starting K3s agent in Docker...'
    docker run -d \
        --name k3s-agent \
        --restart unless-stopped \
        --privileged \
        --network host \
        --pid host \
        --ipc host \
        -v /var/run/docker.sock:/var/run/docker.sock \
        -v /sys:/sys \
        -v /dev:/dev \
        -v k3s-agent-data:/var/lib/rancher/k3s \
        -v k3s-agent-etc:/etc/rancher \
        -e K3S_URL=https://$SERVER_IP:6443 \
        -e K3S_TOKEN='$NODE_TOKEN' \
        -e K3S_NODE_NAME=nas-storage \
        -e K3S_NODE_LABEL='node-role=storage' \
        rancher/k3s:v1.29.0-k3s1 \
        agent

    echo 'Agent container started'
    docker logs -f k3s-agent 2>&1 | head -20
"

echo ""
echo "4. Setting up kubeconfig locally..."
scp <user>@<gpu-host>:/etc/rancher/k3s/k3s.yaml ~/.kube/k3s-config
sed -i '' "s/127.0.0.1/$SERVER_IP/g" ~/.kube/k3s-config

echo ""
echo "5. Checking cluster status..."
export KUBECONFIG=~/.kube/k3s-config
kubectl get nodes

echo ""
echo "✅ K3s Multi-Node Setup Complete!"
echo ""
echo "🎯 Next Steps:"
echo "1. Taint NAS node:     kubectl taint nodes nas-storage storage-only=true:NoSchedule"
echo "2. Deploy storage:     kubectl apply -f storage-workloads.yaml"
echo "3. Deploy compute:     kubectl apply -f gpu-workloads.yaml"
echo ""
echo "📋 To use this cluster:"
echo "export KUBECONFIG=~/.kube/k3s-config"
echo "kubectl get nodes"
