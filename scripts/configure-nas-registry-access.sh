#!/bin/bash

# Configure K3s to access NAS registry
# This script needs to be run on the K3s node (<gpu-host>)

set -e

echo "🔧 Configuring K3s to access NAS registry..."

# Backup existing registries.yaml if it exists
if [ -f /etc/rancher/k3s/registries.yaml ]; then
    echo "📋 Backing up existing registries.yaml..."
    sudo cp /etc/rancher/k3s/registries.yaml /etc/rancher/k3s/registries.yaml.backup
fi

# Create the registries configuration
echo "📝 Creating registries.yaml configuration..."
sudo tee /etc/rancher/k3s/registries.yaml > /dev/null << 'EOF'
# K3s registry configuration to access NAS registry

mirrors:
  # NAS registry for custom images
  "as6604t-b9cb.local:5100":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # IP-based access as fallback  
  "<lan-host>:5100":
    endpoint:
      - "http://<lan-host>:5100"
  
  # Docker Hub pull-through cache via NAS
  "docker.io":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
      - "https://registry-1.docker.io"  # Fallback to Docker Hub

configs:
  # NAS registry configuration (hostname)
  "as6604t-b9cb.local:5100":
    tls:
      insecure_skip_verify: true
  
  # NAS registry configuration (IP address)
  "<lan-host>:5100":
    tls:
      insecure_skip_verify: true
EOF

echo "✅ registries.yaml created"

# Test DNS resolution for NAS hostname
echo "🔍 Testing DNS resolution for NAS..."
nslookup as6604t-b9cb.local || echo "⚠️ DNS resolution failed - will use IP address"

# Add to /etc/hosts if DNS resolution fails
if ! nslookup as6604t-b9cb.local > /dev/null 2>&1; then
    echo "📝 Adding NAS to /etc/hosts..."
    if ! grep -q "as6604t-b9cb.local" /etc/hosts; then
        echo "<lan-host> as6604t-b9cb.local" | sudo tee -a /etc/hosts
        echo "✅ Added NAS hostname to /etc/hosts"
    else
        echo "ℹ️ NAS hostname already in /etc/hosts"
    fi
fi

# Test connectivity to NAS registry
echo "🧪 Testing connectivity to NAS registry..."
curl -f http://as6604t-b9cb.local:5100/v2/ && echo "✅ NAS registry accessible via hostname" || echo "❌ NAS registry not accessible via hostname"
curl -f http://<lan-host>:5100/v2/ && echo "✅ NAS registry accessible via IP" || echo "❌ NAS registry not accessible via IP"

# Restart K3s to apply registry configuration
echo "🔄 Restarting K3s to apply registry configuration..."
sudo systemctl restart k3s

echo "⏳ Waiting for K3s to restart..."
sleep 10

# Verify K3s is running
sudo systemctl status k3s --no-pager

echo "✅ K3s registry configuration complete!"
echo ""
echo "📋 Summary:"
echo "   - NAS registry: http://as6604t-b9cb.local:5100"
echo "   - IP fallback: http://<lan-host>:5100" 
echo "   - Docker Hub via NAS pull-through cache enabled"
echo "   - Insecure (HTTP) access configured"
echo ""
echo "🚀 You can now use images from your NAS registry in Kubernetes!"