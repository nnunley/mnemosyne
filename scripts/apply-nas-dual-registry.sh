#!/bin/bash
# Apply NAS dual registry configuration to K3s

echo "🚀 NAS Dual Registry Setup for K3s"
echo "=================================="
echo ""
echo "✅ Step 1: Pull-through cache deployed on NAS"
echo "   - Port 5200: Docker Hub pull-through cache"
echo "   - Port 5100: Custom images (existing)"
echo ""
echo "📋 Step 2: Apply K3s configuration"
echo ""
echo "Run these commands on the K3s node (<gpu-host>):"
echo ""
echo "ssh <user>@<gpu-host>"
echo ""
cat <<'SCRIPT'
# Create backup of existing configuration
if [ -f /etc/rancher/k3s/registries.yaml ]; then
    sudo cp /etc/rancher/k3s/registries.yaml /etc/rancher/k3s/registries.yaml.$(date +%Y%m%d_%H%M%S).backup
    echo "✅ Backed up existing registries.yaml"
fi

# Apply new registry configuration
sudo tee /etc/rancher/k3s/registries.yaml <<'EOF'
# K3s registry configuration using NAS dual registry setup
mirrors:
  # Docker Hub images go through pull-through cache on port 5200
  "docker.io":
    endpoint:
      - "http://<nas-host>:5200"
  
  # Direct access to NAS registry for custom images (port 5100)
  "<nas-host>:5100":
    endpoint:
      - "http://<nas-host>:5100"
  
  # Pull-through cache registry
  "<nas-host>:5200":
    endpoint:
      - "http://<nas-host>:5200"

configs:
  # Custom image registry (existing)
  "<nas-host>:5100":
    tls:
      insecure_skip_verify: true
  
  # Pull-through cache registry
  "<nas-host>:5200":
    tls:
      insecure_skip_verify: true
EOF

# Restart K3s to apply configuration
echo "🔄 Restarting K3s..."
sudo systemctl restart k3s

# Wait for K3s to be ready
echo "⏳ Waiting for K3s to start..."
sleep 20

# Test the configuration
echo ""
echo "🧪 Testing configuration..."

# Test 1: Check K3s status
echo "1. K3s status:"
sudo systemctl status k3s --no-pager | grep Active

# Test 2: Test pull through cache
echo ""
echo "2. Testing Docker Hub pull-through cache:"
echo "   Pulling alpine:latest (should go through NAS cache)..."
sudo k3s crictl pull alpine:latest

# Test 3: Check if image was cached on NAS
echo ""
echo "3. Checking NAS cache contents:"
curl -s http://<nas-host>:5200/v2/_catalog | jq '.'

# Test 4: List current images
echo ""
echo "4. Current images in K3s:"
sudo k3s crictl images | grep -E "(alpine|ray)" | head -10

echo ""
echo "✅ Configuration complete!"
SCRIPT

echo ""
echo "📋 Step 3: Using the registries"
echo "-------------------------------"
echo ""
echo "For custom images (e.g., ray-ml-sedd):"
echo "1. Build: docker build -t ray-ml-sedd:latest -f docker/ray-ml/Dockerfile ."
echo "2. Tag:  docker tag ray-ml-sedd:latest <nas-host>:5100/ray-ml-sedd:latest"
echo "3. Push: docker push <nas-host>:5100/ray-ml-sedd:latest"
echo "4. Use:  image: <nas-host>:5100/ray-ml-sedd:latest"
echo ""
echo "For Docker Hub images:"
echo "- Just use normally: nginx:latest, rayproject/ray:2.47.1-py311-gpu"
echo "- They're automatically cached through port 5200"
echo ""
echo "📊 Testing the setup:"
echo "-------------------"
echo "- Check NAS registries: curl http://<nas-host>:5100/v2/_catalog"
echo "- Check cache: curl http://<nas-host>:5200/v2/_catalog"
echo "- View cache UI: http://<nas-host>:8090 (if registry UI is running)"