#!/bin/bash
# Set up Git remote via SSH on <gpu-host>

set -e

echo "🚀 Setting up Git remote on <gpu-host>..."

# Define remote details
REMOTE_HOST="<user>@<gpu-host>"
REMOTE_REPO_PATH="~/git/diffusion_model.git"
REMOTE_WORK_PATH="~/development/diffusion_model"

# Create bare repository on remote
echo "📦 Creating bare Git repository on remote..."
ssh $REMOTE_HOST "mkdir -p ~/git && cd ~/git && git init --bare diffusion_model.git"

# Add remote to local repository
echo "🔗 Adding SSH remote to local repository..."
git remote remove ssh-origin 2>/dev/null || true
git remote add ssh-origin ssh://$REMOTE_HOST/~/git/diffusion_model.git

# Push to remote
echo "📤 Pushing code to remote repository..."
git push ssh-origin main

# Clone or update working copy on remote
echo "📥 Setting up working copy on remote..."
ssh $REMOTE_HOST << 'EOF'
if [ -d ~/development/diffusion_model/.git ]; then
    echo "Updating existing repository..."
    cd ~/development/diffusion_model
    git remote remove origin 2>/dev/null || true
    git remote add origin ~/git/diffusion_model.git
    git fetch origin
    git reset --hard origin/main
else
    echo "Cloning fresh repository..."
    mkdir -p ~/development
    cd ~/development
    git clone ~/git/diffusion_model.git
fi
EOF

echo "✅ Git remote setup completed!"
echo ""
echo "📍 Repository locations:"
echo "  - Bare repo: $REMOTE_HOST:~/git/diffusion_model.git"
echo "  - Working copy: $REMOTE_HOST:~/development/diffusion_model"
echo ""
echo "🔧 Git commands:"
echo "  - Push: git push ssh-origin main"
echo "  - Pull on remote: ssh $REMOTE_HOST 'cd ~/development/diffusion_model && git pull'"
