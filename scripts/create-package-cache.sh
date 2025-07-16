#!/bin/bash
# Create package cache directory on the workstation
# Run this script ON THE WORKSTATION (<gpu-host>)

echo "📁 Creating Ray package cache directory..."

# Create the directory
sudo mkdir -p /opt/ray-packages

# Set permissions
sudo chmod 755 /opt/ray-packages

# Verify
if [ -d "/opt/ray-packages" ]; then
    echo "✅ Package cache directory created successfully"
    ls -la /opt/ray-packages
else
    echo "❌ Failed to create package cache directory"
    exit 1
fi

echo ""
echo "Directory ready for Ray package caching!"
