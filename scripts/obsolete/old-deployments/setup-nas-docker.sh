#!/bin/bash
# Setup Docker permissions on Asustor NAS

set -e

NAS_HOST=${NAS_HOSTNAME:-as6604t-b9cb}
SSH_NAS_USER=${SSH_NAS_USER:-norman}

echo "🔧 Setting up Docker permissions on NAS ($NAS_HOST)..."

# Test current Docker access
echo "Testing current Docker access..."
if ssh "$SSH_NAS_USER@$NAS_HOST" "docker ps" >/dev/null 2>&1; then
    echo "✅ Docker already accessible"
    exit 0
fi

echo "🔒 Docker permissions needed. Setting up..."

# Add user to docker group (method 1 - standard Linux)
echo "Attempting to add user to docker group..."
ssh "$SSH_NAS_USER@$NAS_HOST" "sudo usermod -aG docker $SSH_NAS_USER" 2>/dev/null || {
    echo "⚠️  Standard usermod failed, trying alternative methods..."

    # Method 2 - Check if docker group exists and create if needed
    ssh "$SSH_NAS_USER@$NAS_HOST" "
        # Check if docker group exists
        if ! getent group docker >/dev/null 2>&1; then
            echo 'Creating docker group...'
            sudo groupadd docker
        fi

        # Add user to group
        sudo usermod -aG docker $SSH_NAS_USER

        # Fix socket permissions
        sudo chown root:docker /var/run/docker.sock
        sudo chmod 664 /var/run/docker.sock
    " || {
        echo "❌ Failed to setup Docker permissions automatically"
        echo ""
        echo "📋 Manual setup required on NAS:"
        echo "1. SSH to NAS: ssh $SSH_NAS_USER@$NAS_HOST"
        echo "2. Run: sudo usermod -aG docker $SSH_NAS_USER"
        echo "3. Run: sudo chown root:docker /var/run/docker.sock"
        echo "4. Run: sudo chmod 664 /var/run/docker.sock"
        echo "5. Logout and login again"
        exit 1
    }
}

echo "✅ Docker permissions configured"
echo "🔄 Please logout and login to NAS for changes to take effect"
echo ""
echo "Test with: ssh $SSH_NAS_USER@$NAS_HOST 'docker ps'"
