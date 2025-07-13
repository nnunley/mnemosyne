#!/usr/bin/env bash
# Setup Docker to push to MicroK8s registry

set -e

LINUX_HOST="<gpu-host>"
LINUX_USER="ndn"
REGISTRY_PORT="32000"

echo "🐳 Setting up Docker registry access"
echo "==================================="

# Configure Docker daemon on Linux workstation to trust the registry
echo "1️⃣ Configuring Docker daemon on Linux workstation..."
ssh "$LINUX_USER@$LINUX_HOST" 'bash -s' << 'EOF'
set -e

# Check if registry is already configured
if grep -q "<gpu-host>:32000" /etc/docker/daemon.json 2>/dev/null; then
    echo "✅ Registry already configured"
else
    echo "📝 Adding registry to Docker daemon config..."
    # Create or update daemon.json
    sudo mkdir -p /etc/docker

    if [ -f /etc/docker/daemon.json ]; then
        # Backup existing config
        sudo cp /etc/docker/daemon.json /etc/docker/daemon.json.backup

        # Add insecure registry
        sudo jq '. + {"insecure-registries": ((.["insecure-registries"] // []) + ["<gpu-host>:32000"] | unique)}' /etc/docker/daemon.json > /tmp/daemon.json
        sudo mv /tmp/daemon.json /etc/docker/daemon.json
    else
        # Create new config
        echo '{"insecure-registries": ["<gpu-host>:32000"]}' | sudo tee /etc/docker/daemon.json
    fi

    # Restart Docker
    echo "🔄 Restarting Docker daemon..."
    sudo systemctl restart docker

    echo "✅ Docker configured for registry access"
fi
EOF

# Wait for Docker to restart
echo "⏳ Waiting for Docker to restart..."
sleep 5

# Test registry connectivity
echo "2️⃣ Testing registry connectivity..."
ssh "$LINUX_USER@$LINUX_HOST" "curl -s http://<gpu-host>:32000/v2/_catalog || echo 'Registry not accessible'"

echo ""
echo "✅ Docker registry setup complete!"
echo ""
echo "📋 Next steps:"
echo "1. Push image: ./scripts/setup/push-image-to-registry.sh"
echo "2. Deploy cluster: kubectl apply -k kustomize/base"
