#!/bin/bash
# Sync diffusion_model code to <gpu-host> machine

set -e

echo "🚀 Syncing diffusion_model code to <gpu-host>..."

# Define source and destination
SOURCE_DIR="/home/user/development/diffusion_model/"
DEST_HOST="<user>@<gpu-host>"
DEST_DIR="~/development/diffusion_model/"

# Ensure destination directory exists
echo "📁 Creating destination directory if needed..."
ssh $DEST_HOST "mkdir -p ~/development/diffusion_model"

# Sync files using rsync
echo "📦 Syncing files..."
rsync -avz --progress \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.DS_Store' \
  --exclude 'venv/' \
  --exclude '.env' \
  --exclude 'CLAUDE.local.md' \
  --exclude '.idea/' \
  --exclude '.vscode/' \
  --exclude '*.log' \
  --exclude 'checkpoints/' \
  --exclude 'outputs/' \
  --exclude 'wandb/' \
  --exclude 'mlruns/' \
  --exclude 'aim_logs/' \
  --exclude 'k8s/*-rendered-*.yaml' \
  $SOURCE_DIR $DEST_HOST:$DEST_DIR

echo "✅ Sync completed successfully!"
echo ""
echo "📍 Code is now available on <gpu-host> at: ~/development/diffusion_model"
echo ""
echo "To connect and work on the remote machine:"
echo "  ssh <user>@<gpu-host>"
echo "  cd ~/development/diffusion_model"
