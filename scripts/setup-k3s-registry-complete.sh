#!/bin/bash
# Complete setup for K3s to use NAS registry as pull-through cache

echo "📋 K3s Registry Configuration Guide"
echo "=================================="
echo ""
echo "This script shows how to configure K3s to use the NAS registry at as6604t-b9cb.local:5100"
echo "as a pull-through cache for Docker Hub and as a local image registry."
echo ""
echo "⚠️  IMPORTANT: These commands must be run on the K3s node!"
echo ""
echo "Step 1: SSH into the K3s node"
echo "------------------------------"
echo "ssh <user>@<gpu-host>"
echo ""
echo "Step 2: Create the registry configuration"
echo "-----------------------------------------"
cat <<'EOF'
# Backup existing configuration if it exists
sudo cp /etc/rancher/k3s/registries.yaml /etc/rancher/k3s/registries.yaml.backup 2>/dev/null || true

# Create the new registry configuration
sudo tee /etc/rancher/k3s/registries.yaml <<'REGISTRY_CONFIG'
# K3s registry configuration for NAS pull-through cache
mirrors:
  # Docker Hub mirror - all docker.io images will be pulled through the NAS cache
  docker.io:
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # Registry for locally built images
  "as6604t-b9cb.local:5100":
    endpoint:
      - "http://as6604t-b9cb.local:5100"

configs:
  # NAS registry configuration
  "as6604t-b9cb.local:5100":
    tls:
      # Skip TLS verification for local registry
      insecure_skip_verify: true
REGISTRY_CONFIG

# Set proper permissions
sudo chmod 644 /etc/rancher/k3s/registries.yaml

# Restart K3s to apply the configuration
echo "Restarting K3s..."
sudo systemctl restart k3s

# Wait for K3s to be ready
echo "Waiting for K3s to be ready..."
sleep 15

# Verify K3s is running
sudo systemctl status k3s --no-pager

# Check if containerd picked up the registry configuration
echo ""
echo "Checking containerd registry configuration..."
sudo k3s crictl info | grep -A 20 registry || echo "Registry config not found in crictl info"

# Test registry connectivity
echo ""
echo "Testing registry connectivity..."
curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq '.' || echo "Failed to connect to registry"

# Test pulling an image through the cache
echo ""
echo "Testing image pull through cache..."
sudo k3s crictl pull nginx:latest

# Check if the image was cached
echo ""
echo "Checking if nginx image is now in the cache..."
curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq '.'
EOF

echo ""
echo "Step 3: Update your deployments to use the registry"
echo "---------------------------------------------------"
echo ""
echo "For locally built images, use:"
echo "  as6604t-b9cb.local:5100/ray-ml-sedd:latest"
echo ""
echo "For Docker Hub images, K3s will automatically use the cache when pulling:"
echo "  docker.io/library/nginx:latest → cached at NAS"
echo "  rayproject/ray:2.47.1-py311-gpu → cached at NAS"
echo ""
echo "Step 4: Build and push custom images"
echo "------------------------------------"
echo ""
echo "# Set the registry environment variable"
echo "export DOCKER_REGISTRY=as6604t-b9cb.local:5100"
echo ""
echo "# Build and push the Ray ML image"
echo "./scripts/build-ray-ml-image.sh --push"
echo ""
echo "Step 5: Update Ray cluster to use custom image"
echo "----------------------------------------------"
echo ""
echo "Edit your Ray cluster manifest to use:"
echo "  image: as6604t-b9cb.local:5100/ray-ml-sedd:latest"
echo ""
echo "Or continue using the official images with runtime dependency installation:"
echo "  image: rayproject/ray:2.47.1-py311-gpu"
echo ""
echo "Benefits of this setup:"
echo "----------------------"
echo "✅ All Docker Hub images are cached locally on the NAS"
echo "✅ Faster image pulls (local network speed)"
echo "✅ Reduced bandwidth usage"
echo "✅ Works offline after initial cache"
echo "✅ Custom images can be pushed to the same registry"