#!/bin/bash
# Sync code to Linux workstation

echo "Syncing code to <gpu-host>..."

# Use rsync to sync the code (excluding .git and other unnecessary files)
rsync -avz --progress \
  --exclude='.git/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.DS_Store' \
  --exclude='*.egg-info/' \
  --exclude='dist/' \
  --exclude='build/' \
  --exclude='.pytest_cache/' \
  --exclude='.env.local' \
  --exclude='*.log' \
  ./ <user>@<gpu-host>:/home/ndn/development/diffusion_model/

echo "Sync complete!"
echo ""
echo "Next steps on <gpu-host>:"
echo "1. cd /home/ndn/development/diffusion_model"
echo "2. ./scripts/deploy-multi-gpu-training.sh"
