#!/bin/bash
# Migrate repository to Gitea

set -e

echo "🚀 Migrating repository to Gitea"
echo "================================"

GITEA_URL="http://<gpu-host>:30300"
GITEA_USER="gitea"
GITEA_PASS="gitea_password"
REPO_NAME="diffusion_model"

echo ""
echo "📋 Gitea Details:"
echo "  URL: $GITEA_URL"
echo "  SSH: ssh://git@<gpu-host>:30322"
echo ""
echo "⚠️  Please complete Gitea setup first:"
echo "  1. Open: $GITEA_URL"
echo "  2. Complete the installation wizard"
echo "  3. Create a user account"
echo "  4. Run this script again"
echo ""
echo "After setup, this script will:"
echo "  - Update your Git remote to use Gitea"
echo "  - Push the repository to Gitea"
echo "  - Show you how to clone from Gitea"
echo ""

read -p "Have you completed Gitea setup? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Please complete Gitea setup first at: $GITEA_URL"
    exit 1
fi

# Update Git remote
echo ""
echo "🔧 Updating Git remote to Gitea..."
git remote set-url origin "$GITEA_URL/$GITEA_USER/$REPO_NAME.git"

# Push to Gitea
echo "📤 Pushing repository to Gitea..."
git push -u origin main || {
    echo ""
    echo "⚠️  Push failed. Please ensure:"
    echo "  1. You've created the repository in Gitea"
    echo "  2. Or enable 'push to create' in Gitea settings"
    echo ""
    echo "To create manually:"
    echo "  1. Go to: $GITEA_URL"
    echo "  2. Click 'New Repository'"
    echo "  3. Name: $REPO_NAME"
    echo "  4. Run: git push -u origin main"
}

echo ""
echo "✅ Migration complete!"
echo ""
echo "🔗 Access your repository:"
echo "  Web: $GITEA_URL/$GITEA_USER/$REPO_NAME"
echo "  HTTP: $GITEA_URL/$GITEA_USER/$REPO_NAME.git"
echo "  SSH: ssh://git@<gpu-host>:30322/$GITEA_USER/$REPO_NAME.git"
