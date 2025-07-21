#!/bin/bash
# Check what type of Docker registry is running on the NAS

echo "🔍 Checking NAS Registry Configuration"
echo "====================================="
echo ""

REGISTRY_HOST="as6604t-b9cb.local"
REGISTRY_PORT="5100"
REGISTRY_URL="http://${REGISTRY_HOST}:${REGISTRY_PORT}"

echo "Registry URL: ${REGISTRY_URL}"
echo ""

# Check if registry is accessible
echo "1. Testing registry connectivity..."
if curl -s -f "${REGISTRY_URL}/v2/" > /dev/null 2>&1; then
    echo "✅ Registry is accessible"
else
    echo "❌ Registry is not accessible"
    exit 1
fi

# Check catalog
echo ""
echo "2. Current repositories in registry:"
curl -s "${REGISTRY_URL}/v2/_catalog" | jq -r '.repositories[]' 2>/dev/null | head -20 || echo "Failed to get catalog"

# Test if it's a pull-through cache by trying to pull a Docker Hub image
echo ""
echo "3. Testing if registry acts as a pull-through cache..."
echo "   Attempting to pull hello-world from Docker Hub through the registry..."

# Method 1: Try to get manifest for a Docker Hub image
echo ""
echo "   Test 1: Checking for library/hello-world (Docker Hub format):"
response=$(curl -s -o /dev/null -w "%{http_code}" "${REGISTRY_URL}/v2/library/hello-world/manifests/latest")
if [ "$response" = "200" ]; then
    echo "   ✅ Registry can proxy Docker Hub images (pull-through cache)"
elif [ "$response" = "404" ]; then
    echo "   ❌ Image not found (404) - Registry is NOT configured as pull-through cache"
else
    echo "   ⚠️  Unexpected response: $response"
fi

# Method 2: Check for proxy configuration indicators
echo ""
echo "   Test 2: Checking for Docker Hub repository prefixes:"
if curl -s "${REGISTRY_URL}/v2/_catalog" | jq -r '.repositories[]' 2>/dev/null | grep -q "library/"; then
    echo "   ✅ Found Docker Hub library images - likely a pull-through cache"
else
    echo "   ℹ️  No Docker Hub library images found"
fi

# Method 3: Try to pull through Docker daemon
echo ""
echo "4. Testing with Docker daemon (if available):"
if command -v docker &> /dev/null; then
    echo "   Attempting: docker pull ${REGISTRY_HOST}:${REGISTRY_PORT}/library/alpine:latest"
    if docker pull "${REGISTRY_HOST}:${REGISTRY_PORT}/library/alpine:latest" 2>&1 | grep -q "Pull complete"; then
        echo "   ✅ Successfully pulled through registry - it's a pull-through cache!"
        docker rmi "${REGISTRY_HOST}:${REGISTRY_PORT}/library/alpine:latest" 2>/dev/null
    else
        echo "   ❌ Failed to pull - registry is NOT a pull-through cache"
    fi
else
    echo "   ⚠️  Docker not available for testing"
fi

# Check if Harbor is involved
echo ""
echo "5. Checking for Harbor installation:"
# Check common Harbor API endpoints
for endpoint in "/api/systeminfo" "/api/v2.0/systeminfo" "/api/version"; do
    response=$(curl -s -o /dev/null -w "%{http_code}" "${REGISTRY_URL}${endpoint}")
    if [ "$response" = "200" ]; then
        echo "   ✅ Found Harbor endpoint: ${endpoint}"
        curl -s "${REGISTRY_URL}${endpoint}" | jq '.' 2>/dev/null | head -10
        break
    fi
done

# Check HTTPS on standard Harbor port
if curl -k -s -f "https://${REGISTRY_HOST}/api/systeminfo" > /dev/null 2>&1; then
    echo "   ✅ Harbor found on HTTPS default port"
    curl -k -s "https://${REGISTRY_HOST}/api/systeminfo" | jq '.harbor_version' 2>/dev/null
fi

echo ""
echo "📊 Summary:"
echo "-----------"
if [ "$response" = "200" ] || curl -s "${REGISTRY_URL}/v2/_catalog" | jq -r '.repositories[]' 2>/dev/null | grep -q "library/"; then
    echo "✅ The registry at ${REGISTRY_URL} appears to be configured as a PULL-THROUGH CACHE"
    echo "   - It can proxy and cache images from Docker Hub"
    echo "   - Images are cached after first pull"
else
    echo "❌ The registry at ${REGISTRY_URL} is a STANDARD REGISTRY (not pull-through)"
    echo "   - It only stores images that are explicitly pushed to it"
    echo "   - It does NOT proxy requests to Docker Hub"
    echo ""
    echo "💡 To use it as a pull-through cache, you would need to:"
    echo "   1. Reconfigure the registry with proxy settings"
    echo "   2. Or deploy a new registry instance with proxy configuration"
    echo "   3. Or use Harbor which has built-in proxy cache features"
fi
