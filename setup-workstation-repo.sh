#!/bin/bash
# Setup script to clone diffusion_model on workstation

WORKSTATION_IP="<gpu-host>"
WORKSTATION_USER="ndn"

echo "🔧 Setting up diffusion_model repository on workstation..."

# SSH to workstation and clone the repo
ssh ${WORKSTATION_USER}@${WORKSTATION_IP} 'bash -s' << 'ENDSSH'
  # Create development directory if it doesn't exist
  mkdir -p ~/development
  cd ~/development

  # Check if repo already exists
  if [ -d "diffusion_model" ]; then
    echo "📁 Repository already exists at ~/development/diffusion_model"
    cd diffusion_model
    git pull
  else
    echo "📥 Cloning diffusion_model repository..."
    # Try to clone from Gitea first
    if git clone http://gitea.gitea.svc.cluster.local:3000/ndn/diffusion_model.git 2>/dev/null; then
      echo "✅ Cloned from Gitea"
    else
      # Fallback to local path
      echo "📂 Gitea not accessible, trying local copy..."
      cp -r /home/user/development/diffusion_model ~/development/
      echo "✅ Copied from local path"
    fi
  fi

  # Show the result
  echo ""
  echo "📍 Repository location: $(pwd)"
  ls -la
ENDSSH

echo "✅ Setup complete!"
