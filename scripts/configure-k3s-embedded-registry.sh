#!/bin/bash
# Configure K3s embedded registry to use NAS as pull-through cache

echo "🔧 Configuring K3s Embedded Registry with NAS Pull-Through Cache"
echo "=============================================================="
echo ""
echo "This configures K3s's built-in containerd to use your NAS registry"
echo "as a pull-through cache for ALL container registries."
echo ""
echo "📝 Instructions for K3s Node (<gpu-host>):"
echo "--------------------------------------------"
echo ""
echo "1. SSH into the K3s node:"
echo "   ssh <user>@<gpu-host>"
echo ""
echo "2. Run the following commands:"
echo ""
cat <<'SCRIPT'
# Create K3s registry configuration directory
sudo mkdir -p /etc/rancher/k3s

# Backup existing configuration
if [ -f /etc/rancher/k3s/registries.yaml ]; then
    sudo cp /etc/rancher/k3s/registries.yaml /etc/rancher/k3s/registries.yaml.$(date +%Y%m%d_%H%M%S).backup
    echo "✅ Backed up existing registries.yaml"
fi

# Create the registry configuration for K3s embedded registry
sudo tee /etc/rancher/k3s/registries.yaml <<'EOF'
# K3s embedded registry configuration with NAS pull-through cache
mirrors:
  # Docker Hub mirror through NAS
  "docker.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # For images without registry prefix (e.g., "nginx" instead of "docker.io/nginx")
  "registry-1.docker.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # GitHub Container Registry through NAS
  "ghcr.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # Google Container Registry through NAS
  "gcr.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # Kubernetes registry through NAS
  "registry.k8s.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # Quay registry through NAS
  "quay.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # Local NAS registry for custom images
  "as6604t-b9cb.local:5100":
    endpoint:
      - "http://as6604t-b9cb.local:5100"

configs:
  # NAS registry configuration
  "as6604t-b9cb.local:5100":
    tls:
      insecure_skip_verify: true
EOF

# Set correct permissions
sudo chmod 644 /etc/rancher/k3s/registries.yaml
sudo chown root:root /etc/rancher/k3s/registries.yaml

echo "✅ Registry configuration created"

# Restart K3s to apply the new configuration
echo "🔄 Restarting K3s to apply configuration..."
sudo systemctl restart k3s

# Wait for K3s to be ready
echo "⏳ Waiting for K3s to be ready..."
sleep 20

# Verify K3s is running
echo "📊 K3s status:"
sudo systemctl status k3s --no-pager | head -20

# Test the configuration
echo ""
echo "🧪 Testing registry configuration..."

# Check if containerd loaded the registry config
echo ""
echo "1. Checking containerd configuration:"
sudo k3s crictl info | grep -A 30 registry || echo "Note: Registry config might not show in crictl info"

# Test connectivity to NAS registry
echo ""
echo "2. Testing NAS registry connectivity:"
if curl -s -f http://as6604t-b9cb.local:5100/v2/_catalog > /dev/null 2>&1; then
    echo "✅ Successfully connected to NAS registry"
    echo "📦 Current repositories:"
    curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq -r '.repositories[]' 2>/dev/null | head -10
else
    echo "❌ Failed to connect to NAS registry"
fi

# Test pulling an image
echo ""
echo "3. Testing image pull through cache:"
echo "   Pulling nginx:alpine (small image for testing)..."
sudo k3s crictl pull nginx:alpine

# Verify the image was pulled
if sudo k3s crictl images | grep -q nginx; then
    echo "✅ Successfully pulled nginx:alpine"
else
    echo "❌ Failed to pull nginx:alpine"
fi

# Show current images
echo ""
echo "4. Current images in K3s:"
sudo k3s crictl images | head -10

echo ""
echo "✅ Configuration complete!"
SCRIPT

echo ""
echo "📌 How it works:"
echo "----------------"
echo "1. When K3s pulls any image, it first checks the NAS registry"
echo "2. If the image exists in the NAS cache, it's pulled from there (fast!)"
echo "3. If not, the NAS registry pulls it from the upstream and caches it"
echo "4. Future pulls of the same image will be served from the NAS cache"
echo ""
echo "📦 Examples:"
echo "-----------"
echo "• docker.io/nginx:latest → pulled through as6604t-b9cb.local:5100"
echo "• rayproject/ray:2.47.1-py311-gpu → cached at NAS on first pull"
echo "• ghcr.io/your/image:tag → proxied and cached through NAS"
echo "• as6604t-b9cb.local:5100/ray-ml-sedd:latest → direct from NAS"
echo ""
echo "🎯 Benefits:"
echo "-----------"
echo "✅ Faster image pulls (LAN speed vs internet)"
echo "✅ Bandwidth savings (images cached once)"
echo "✅ Works with all container registries"
echo "✅ Transparent to applications (no manifest changes needed)"
echo "✅ Centralized image cache for all nodes"