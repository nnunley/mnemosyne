#!/bin/bash
# Configure K3s to use existing NAS registry and set up pull-through cache

echo "🔧 K3s + NAS Registry Integration"
echo "================================="
echo ""
echo "This configures K3s to:"
echo "1. Use the existing NAS registry (port 5100) for custom images"
echo "2. Set up a pull-through cache on the NAS (port 5200) for Docker Hub"
echo "3. Configure K3s to use both registries optimally"
echo ""

echo "📋 Step 1: Deploy pull-through cache on NAS (port 5200)"
echo "-------------------------------------------------------"
echo "Run this locally (it will use docker context nas-local):"
echo ""
cat <<'LOCAL_SCRIPT'
# Switch to NAS Docker context
docker context use nas-local

# Check if pullthrough-cache already exists
if docker ps -a | grep -q pullthrough-cache; then
    echo "Pull-through cache already exists. Removing old container..."
    docker stop pullthrough-cache 2>/dev/null
    docker rm pullthrough-cache 2>/dev/null
fi

# Deploy pull-through cache for Docker Hub
docker run -d \
  --name pullthrough-cache \
  --restart=unless-stopped \
  -p 5200:5000 \
  -v pullthrough-cache-data:/var/lib/registry \
  -e REGISTRY_PROXY_REMOTEURL="https://registry-1.docker.io" \
  -e REGISTRY_HTTP_ADDR=":5000" \
  -e REGISTRY_STORAGE_DELETE_ENABLED="true" \
  registry:2

echo "✅ Pull-through cache deployed on NAS port 5200"

# Test it
echo "Testing pull-through cache..."
docker pull as6604t-b9cb.local:5200/library/hello-world:latest
LOCAL_SCRIPT

echo ""
echo "📋 Step 2: Configure K3s to use both registries"
echo "-----------------------------------------------"
echo "SSH to K3s node and run:"
echo ""
cat <<'K3S_SCRIPT'
# Create K3s registry configuration
sudo tee /etc/rancher/k3s/registries.yaml <<'EOF'
# K3s registry configuration using NAS registries

mirrors:
  # Docker Hub images go through pull-through cache on port 5200
  "docker.io":
    endpoint:
      - "http://as6604t-b9cb.local:5200"
  
  # Direct access to NAS registry for custom images (port 5100)
  "as6604t-b9cb.local:5100":
    endpoint:
      - "http://as6604t-b9cb.local:5100"
  
  # Pull-through cache registry
  "as6604t-b9cb.local:5200":
    endpoint:
      - "http://as6604t-b9cb.local:5200"

configs:
  # Custom image registry (existing)
  "as6604t-b9cb.local:5100":
    tls:
      insecure_skip_verify: true
  
  # Pull-through cache registry
  "as6604t-b9cb.local:5200":
    tls:
      insecure_skip_verify: true
EOF

# Restart K3s
sudo systemctl restart k3s
echo "✅ K3s configured to use NAS registries"

# Wait for K3s
sleep 20

# Test the configuration
echo ""
echo "Testing configuration..."
echo "1. Pull nginx through cache (should cache on NAS):"
sudo k3s crictl pull nginx:latest

echo ""
echo "2. Current images:"
sudo k3s crictl images | grep nginx
K3S_SCRIPT

echo ""
echo "📋 Step 3: Update your deployments"
echo "----------------------------------"
echo ""
echo "For custom images (like ray-ml-sedd):"
echo "  1. Build locally: docker build -t ray-ml-sedd:latest ."
echo "  2. Tag for NAS: docker tag ray-ml-sedd:latest as6604t-b9cb.local:5100/ray-ml-sedd:latest"
echo "  3. Push to NAS: docker push as6604t-b9cb.local:5100/ray-ml-sedd:latest"
echo "  4. Use in K8s: image: as6604t-b9cb.local:5100/ray-ml-sedd:latest"
echo ""
echo "For Docker Hub images:"
echo "  - Just use normally (e.g., nginx:latest, rayproject/ray:2.47.1-py311-gpu)"
echo "  - They'll be automatically cached through port 5200"
echo ""
echo "📊 Summary:"
echo "----------"
echo "✅ Port 5100: Your custom images (push/pull)"
echo "✅ Port 5200: Docker Hub cache (automatic)"
echo "✅ All Docker Hub pulls are cached on NAS"
echo "✅ Custom images remain separate and organized"