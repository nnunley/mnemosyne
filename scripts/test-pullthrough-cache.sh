#!/bin/bash
# Test the pull-through cache is working

echo "🧪 Testing Pull-Through Cache"
echo "============================"
echo ""
echo "Run this on the K3s node to verify caching is working:"
echo ""
cat <<'TEST'
# Remove a test image if it exists
echo "1. Removing test image if present..."
sudo k3s crictl rmi docker.io/library/hello-world:latest 2>/dev/null || true

# Pull the image (should go through cache)
echo ""
echo "2. Pulling hello-world:latest..."
sudo k3s crictl pull hello-world:latest

# Check if it's now in the NAS cache
echo ""
echo "3. Checking NAS cache (port 5200):"
curl -s http://<nas-host>:5200/v2/_catalog | jq '.'

# Try another image that's less likely to be cached
echo ""
echo "4. Testing with busybox image..."
sudo k3s crictl rmi busybox:latest 2>/dev/null || true
sudo k3s crictl pull busybox:latest

echo ""
echo "5. Final cache check:"
curl -s http://<nas-host>:5200/v2/_catalog | jq '.'

# Check the logs of the pull-through cache
echo ""
echo "6. Recent activity in pull-through cache (last 20 lines):"
ssh <user>@<nas-host> "docker logs pullthrough-cache --tail 20"

# Verify which registry endpoint K3s is using
echo ""
echo "7. Checking K3s registry configuration:"
sudo cat /etc/rancher/k3s/registries.yaml | grep -A 3 "docker.io"
TEST
