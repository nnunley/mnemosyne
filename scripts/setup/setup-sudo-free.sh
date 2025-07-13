#!/usr/bin/env bash
# One-time setup to avoid sudo requirements

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🔧 Setting up sudo-free access"
echo "=============================="
echo ""
echo "This script will help you set up sudo-free access."
echo "You'll need to run some commands on the Linux workstation."
echo ""

# Step 1: Add user to microk8s group
echo "1️⃣ On the Linux workstation, run these commands:"
echo "-------------------------------------------"
echo "sudo usermod -a -G microk8s $USER"
echo "sudo chown -R $USER ~/.kube"
echo "newgrp microk8s"
echo ""
echo "Then logout and login again for group changes to take effect."
echo ""

# Step 2: Get kubeconfig
echo "2️⃣ Copy MicroK8s config (after group setup):"
echo "----------------------------------------"
echo "On Linux workstation:"
echo "microk8s config > ~/microk8s-config"
echo ""
echo "On Mac:"
echo "scp ${LINUX_SSH}:~/microk8s-config ~/.kube/microk8s-config"
echo "export KUBECONFIG=~/.kube/microk8s-config"
echo ""

# Step 3: Install img in user directory
echo "3️⃣ Install img without sudo (on Linux workstation):"
echo "----------------------------------------------"
cat << 'EOF'
mkdir -p ~/.local/bin
wget https://github.com/genuinetools/img/releases/download/v0.5.11/img-linux-amd64 -O ~/.local/bin/img
chmod +x ~/.local/bin/img
echo 'export PATH=$HOME/.local/bin:$PATH' >> ~/.bashrc
source ~/.bashrc
img version
EOF
echo ""

# Step 4: Test access
echo "4️⃣ Test commands (should work without sudo):"
echo "-----------------------------------------"
echo "microk8s status"
echo "microk8s ctr images ls"
echo "img version"
echo ""

echo "📝 Add to your ~/.bashrc or ~/.zshrc on Mac:"
echo "export KUBECONFIG=~/.kube/microk8s-config"
