#!/bin/bash
# Configure K3s to use NAS registry at as6604t-b9cb.local:5100

echo "🔧 Configuring K3s to use NAS registry"
echo "====================================="
echo ""
echo "This script generates the K3s registry configuration for the NAS registry."
echo ""
echo "⚠️  IMPORTANT: Run these commands on the K3s node (<gpu-host>):"
echo ""
echo "ssh <user>@<gpu-host>"
echo ""
echo "Then execute:"
echo ""
cat <<'EOF'
# Create K3s registry configuration
sudo mkdir -p /etc/rancher/k3s

# Create registries.yaml for K3s
sudo tee /etc/rancher/k3s/registries.yaml <<'REGISTRY_CONFIG'
mirrors:
  docker.io:
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  "as6604t-b9cb.local:5100":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
configs:
  "as6604t-b9cb.local:5100":
    tls:
      insecure_skip_verify: true
REGISTRY_CONFIG

# Restart K3s to apply the configuration
sudo systemctl restart k3s

# Wait for K3s to be ready
sleep 10

# Verify the configuration
echo "Checking K3s registry configuration..."
sudo k3s crictl info | grep -A 10 registry

# Test registry connectivity from K3s node
echo ""
echo "Testing registry connectivity..."
curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq '.'
EOF

echo ""
echo "After configuring K3s, you can:"
echo "1. Build and push images: ./scripts/build-ray-ml-image.sh --push"
echo "2. Update Ray cluster to use: as6604t-b9cb.local:5100/ray-ml-sedd:latest"
