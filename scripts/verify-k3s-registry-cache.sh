#!/bin/bash
# Verify K3s is using NAS registry as pull-through cache

echo "🔍 Verifying K3s Registry Pull-Through Cache"
echo "=========================================="
echo ""
echo "Run this AFTER configuring K3s with registries.yaml"
echo ""
echo "Commands to run on K3s node (<gpu-host>):"
echo ""
cat <<'VERIFY'
# 1. Check current registry configuration
echo "📋 Current K3s registry configuration:"
sudo cat /etc/rancher/k3s/registries.yaml

# 2. Clear any existing test images
echo ""
echo "🧹 Removing test images if they exist..."
sudo k3s crictl rmi docker.io/library/hello-world:latest 2>/dev/null || true
sudo k3s crictl rmi hello-world:latest 2>/dev/null || true

# 3. Check what's currently in the NAS registry
echo ""
echo "📦 Current images in NAS registry:"
curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq '.'

# 4. Pull a test image
echo ""
echo "🚀 Pulling hello-world:latest through K3s..."
time sudo k3s crictl pull hello-world:latest

# 5. Check if the image is now cached in NAS
echo ""
echo "🔍 Checking if hello-world is now in NAS cache..."
sleep 2
curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq '.' | grep -q hello-world && echo "✅ Image is cached!" || echo "❌ Image not found in cache"

# 6. Pull the same image again (should be faster)
echo ""
echo "🚀 Pulling hello-world:latest again (should be from cache)..."
sudo k3s crictl rmi hello-world:latest 2>/dev/null
time sudo k3s crictl pull hello-world:latest

# 7. Test with a larger image
echo ""
echo "🐳 Testing with larger image (alpine:latest)..."
sudo k3s crictl rmi alpine:latest 2>/dev/null || true
echo "First pull (from internet through NAS):"
time sudo k3s crictl pull alpine:latest

echo ""
echo "Removing and pulling again (should be from NAS cache):"
sudo k3s crictl rmi alpine:latest
time sudo k3s crictl pull alpine:latest

# 8. Show pull-through cache statistics
echo ""
echo "📊 Images now cached in NAS:"
curl -s http://as6604t-b9cb.local:5100/v2/_catalog | jq -r '.repositories[]' | sort

# 9. Test pulling your Ray image
echo ""
echo "🤖 Testing Ray image pull..."
echo "Pulling rayproject/ray:2.47.1-py311-gpu (this is large, will take time on first pull)..."
time sudo k3s crictl pull rayproject/ray:2.47.1-py311-gpu || echo "Ray image pull failed"

echo ""
echo "✅ Verification complete!"
echo ""
echo "💡 Tips:"
echo "- First pulls will be slower (downloading from internet)"
echo "- Subsequent pulls should be much faster (from NAS cache)"
echo "- Check NAS registry logs for pull-through activity"
echo "- All nodes in the cluster will benefit from the shared cache"
VERIFY
