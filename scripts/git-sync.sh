#!/bin/bash
# Git sync helper for diffusion_model project

set -e

echo "🔄 Git Sync Helper for diffusion_model"
echo "======================================"

# Check current branch
CURRENT_BRANCH=$(git branch --show-current)
echo "📍 Current branch: $CURRENT_BRANCH"

# Show remote info
echo ""
echo "🌐 Remote repository:"
git remote -v | grep origin | head -1

# Function to push changes
push_changes() {
    echo ""
    echo "📤 Pushing to remote..."
    git push origin $CURRENT_BRANCH
    echo "✅ Push completed!"
}

# Function to pull changes
pull_changes() {
    echo ""
    echo "📥 Pulling from remote..."
    git pull origin $CURRENT_BRANCH
    echo "✅ Pull completed!"
}

# Function to sync working copy on remote
sync_remote() {
    echo ""
    echo "🔄 Syncing working copy on <gpu-host>..."
    ssh <user>@<gpu-host> "cd ~/development/diffusion_model && git pull origin main"
    echo "✅ Remote sync completed!"
}

# Main menu
if [ "$1" == "push" ]; then
    push_changes
elif [ "$1" == "pull" ]; then
    pull_changes
elif [ "$1" == "sync" ]; then
    sync_remote
elif [ "$1" == "all" ]; then
    push_changes
    sync_remote
else
    echo ""
    echo "Usage:"
    echo "  ./scripts/git-sync.sh push   # Push local changes to remote"
    echo "  ./scripts/git-sync.sh pull   # Pull remote changes to local"
    echo "  ./scripts/git-sync.sh sync   # Update working copy on <gpu-host>"
    echo "  ./scripts/git-sync.sh all    # Push and sync remote"
    echo ""
    echo "Current status:"
    git status --short
fi
