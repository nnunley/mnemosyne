#!/bin/bash
# K3s Image Cleanup Script
# This script helps clean up unused container images on k3s nodes

echo "🧹 K3s Container Image Cleanup Script"
echo "====================================="

# Check if running as root
if [ "$EUID" -ne 0 ]; then
    echo "❌ This script must be run as root on the k3s node"
    echo "   SSH into your node and run: sudo bash k3s_image_cleanup.sh"
    exit 1
fi

echo ""
echo "📊 Current disk usage:"
df -h /var/lib/rancher/k3s/

echo ""
echo "📦 Listing container images..."
crictl images | head -20

echo ""
echo "🔍 Finding unused images..."
# Get all image IDs in use by containers
USED_IMAGES=$(crictl ps -a --no-trunc -o json | jq -r '.containers[].image.image')
ALL_IMAGES=$(crictl images -q)

echo ""
echo "⚠️  WARNING: This will remove unused container images."
echo "   Kubernetes will re-pull images as needed, but this may cause delays."
read -p "   Continue with cleanup? (y/N) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🗑️  Removing unused images..."

    # First try k3s built-in cleanup
    echo "   Running k3s crictl rmi --prune..."
    crictl rmi --prune

    # If that doesn't work well, we can be more aggressive
    echo ""
    echo "   Checking for additional unused images..."
    for image in $ALL_IMAGES; do
        if ! echo "$USED_IMAGES" | grep -q "$image"; then
            echo "   Removing: $image"
            crictl rmi "$image" 2>/dev/null || true
        fi
    done

    echo ""
    echo "🧹 Running containerd garbage collection..."
    # Force containerd GC
    systemctl restart k3s

    echo ""
    echo "✅ Cleanup complete!"
    echo ""
    echo "📊 New disk usage:"
    df -h /var/lib/rancher/k3s/
else
    echo "❌ Cleanup cancelled."
fi

echo ""
echo "💡 Additional manual cleanup options:"
echo "   1. Clean k3s agent data: rm -rf /var/lib/rancher/k3s/agent/containerd/io.containerd.content.v1.content/blobs/sha256/*"
echo "   2. Clean build cache: crictl rmi --all"
echo "   3. Restart k3s: systemctl restart k3s"
