#!/bin/bash
# Deploy a pull-through cache registry on the NAS using Docker

echo "🚀 Deploying Pull-Through Cache Registry on NAS"
echo "=============================================="
echo ""
echo "This script creates a Docker Registry configured as a pull-through cache"
echo "for Docker Hub on your NAS."
echo ""

# Configuration
CACHE_PORT=5200  # Different port to avoid conflict with existing registry
CACHE_NAME="pullthrough-cache"
REGISTRY_IMAGE="registry:2"

echo "📋 Configuration:"
echo "  - Port: $CACHE_PORT"
echo "  - Container: $CACHE_NAME"
echo "  - Image: $REGISTRY_IMAGE"
echo ""

# Check if we're on the right Docker context
echo "🔄 Switching to NAS Docker context..."
docker context use nas-local

echo ""
echo "📦 Creating pull-through cache registry..."
docker run -d \
  --name $CACHE_NAME \
  --restart=unless-stopped \
  -p $CACHE_PORT:5000 \
  -v ${CACHE_NAME}-data:/var/lib/registry \
  -e REGISTRY_PROXY_REMOTEURL="https://registry-1.docker.io" \
  -e REGISTRY_PROXY_USERNAME="" \
  -e REGISTRY_PROXY_PASSWORD="" \
  -e REGISTRY_HTTP_ADDR=":5000" \
  -e REGISTRY_STORAGE_DELETE_ENABLED="true" \
  -e REGISTRY_STORAGE_CACHE_BLOBDESCRIPTOR="inmemory" \
  -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Origin='["*"]' \
  -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Methods='["HEAD","GET","OPTIONS","DELETE","PUT","POST"]' \
  -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Headers='["Authorization","Accept","Content-Type"]' \
  $REGISTRY_IMAGE

# Check if container started
if docker ps | grep -q $CACHE_NAME; then
    echo "✅ Pull-through cache registry started successfully!"
else
    echo "❌ Failed to start registry. Checking logs..."
    docker logs $CACHE_NAME
    exit 1
fi

# Wait for registry to be ready
echo ""
echo "⏳ Waiting for registry to be ready..."
sleep 5

# Test the registry
echo ""
echo "🧪 Testing pull-through cache..."
echo "  1. Checking registry health:"
curl -s http://as6604t-b9cb.local:$CACHE_PORT/v2/ && echo "  ✅ Registry is responding" || echo "  ❌ Registry not accessible"

echo ""
echo "  2. Testing pull-through functionality:"
echo "     Attempting to pull hello-world through cache..."
docker pull as6604t-b9cb.local:$CACHE_PORT/library/hello-world:latest 2>&1 | grep -E "(Pulling|Pull complete|Downloaded)" | head -5

# Check if image was cached
echo ""
echo "  3. Checking cached images:"
curl -s http://as6604t-b9cb.local:$CACHE_PORT/v2/_catalog | jq '.'

echo ""
echo "📝 K3s Configuration:"
echo "--------------------"
echo "Add this to /etc/rancher/k3s/registries.yaml on your K3s node:"
echo ""
cat <<EOF
mirrors:
  docker.io:
    endpoint:
      - "http://as6604t-b9cb.local:$CACHE_PORT"
  "as6604t-b9cb.local:$CACHE_PORT":
    endpoint:
      - "http://as6604t-b9cb.local:$CACHE_PORT"

configs:
  "as6604t-b9cb.local:$CACHE_PORT":
    tls:
      insecure_skip_verify: true
EOF

echo ""
echo "Then restart K3s: sudo systemctl restart k3s"
echo ""
echo "✅ Pull-through cache is now available at:"
echo "   http://as6604t-b9cb.local:$CACHE_PORT"
echo ""
echo "📌 Usage examples:"
echo "  - Pull nginx: docker pull as6604t-b9cb.local:$CACHE_PORT/library/nginx:latest"
echo "  - In K3s: All docker.io images will automatically use this cache"
