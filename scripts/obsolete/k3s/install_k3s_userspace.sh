#!/bin/bash
# Install K3s in user space on ASUS Lockerstor NAS

echo "🚀 Installing K3s in User Space"
echo "==============================="
echo ""

# Install K3s on NAS (userspace)
ssh <user>@as6604t-b9cb "
    echo '📦 Setting up K3s in user directory...'
    mkdir -p ~/k3s/{bin,data,logs}
    cd ~/k3s/bin

    # Download K3s binary
    curl -L https://github.com/k3s-io/k3s/releases/download/v1.33.1+k3s1/k3s -o k3s
    chmod +x k3s

    echo '✅ K3s binary installed to ~/k3s/bin/k3s'

    # Create startup script
    cat > start-k3s-server.sh << 'EOF'
#!/bin/bash
export K3S_DATASTORE_ENDPOINT=\"sqlite:///home/norman/k3s/data/k3s.db\"
export K3S_TOKEN=\"sedd-k3s-cluster-token\"
export KUBECONFIG=\"/home/norman/k3s/data/kubeconfig.yaml\"

# Start K3s server without systemd
./k3s server \\
    --data-dir /home/norman/k3s/data \\
    --log /home/norman/k3s/logs/k3s.log \\
    --bind-address 0.0.0.0 \\
    --https-listen-port 6443 \\
    --disable traefik \\
    --disable servicelb \\
    --disable local-storage \\
    --write-kubeconfig /home/norman/k3s/data/kubeconfig.yaml \\
    --write-kubeconfig-mode 644 \\
    --token \$K3S_TOKEN
EOF

    chmod +x start-k3s-server.sh
    echo '✅ Startup script created'

    # Create stop script
    cat > stop-k3s.sh << 'EOF'
#!/bin/bash
pkill -f k3s || echo 'K3s not running'
EOF

    chmod +x stop-k3s.sh

    # Create kubeconfig access script
    cat > kubectl.sh << 'EOF'
#!/bin/bash
export KUBECONFIG=\"/home/norman/k3s/data/kubeconfig.yaml\"
./k3s kubectl \"\$@\"
EOF

    chmod +x kubectl.sh

    echo '✅ Management scripts created'
    echo ''
    echo 'Created files:'
    ls -la ~/k3s/bin/
"

# Create workstation agent setup
echo ""
echo "📡 Setting up workstation K3s agent..."

# Get NAS IP for K3s server connection
NAS_IP="<nas-host>"  # From previous discovery

ssh <user>@<gpu-host> "
    echo 'Setting up K3s agent on workstation...'
    mkdir -p ~/k3s/bin
    cd ~/k3s/bin

    # Download K3s binary for workstation
    curl -L https://github.com/k3s-io/k3s/releases/download/v1.33.1+k3s1/k3s -o k3s
    chmod +x k3s

    # Create agent startup script
    cat > start-k3s-agent.sh << EOF
#!/bin/bash
export K3S_TOKEN=\"sedd-k3s-cluster-token\"
export K3S_URL=\"https://$NAS_IP:6443\"
export K3S_NODE_NAME=\"workstation-gpu\"

# Start K3s agent
./k3s agent \\
    --server \\\$K3S_URL \\
    --token \\\$K3S_TOKEN \\
    --node-label \"gpu=true\" \\
    --node-label \"gpu.count=2\" \\
    --node-label \"role=worker\" \\
    --kubelet-arg \"feature-gates=DevicePlugins=true\"
EOF

    chmod +x start-k3s-agent.sh

    echo '✅ Agent setup complete'
"

echo ""
echo "🔧 Creating management scripts..."

# Create local management script
cat > manage_k3s_cluster.sh << 'EOF'
#!/bin/bash
# Manage K3s cluster

case "$1" in
    start)
        echo "🚀 Starting K3s cluster..."
        echo "Starting server on NAS..."
        ssh <user>@as6604t-b9cb "cd ~/k3s/bin && ./start-k3s-server.sh &"

        sleep 15

        echo "Starting agent on workstation..."
        ssh <user>@<gpu-host> "cd ~/k3s/bin && ./start-k3s-agent.sh &"

        sleep 10
        echo "✅ Cluster should be starting..."
        ;;

    stop)
        echo "🛑 Stopping K3s cluster..."
        ssh <user>@<gpu-host> "pkill -f k3s"
        ssh <user>@as6604t-b9cb "cd ~/k3s/bin && ./stop-k3s.sh"
        echo "✅ Cluster stopped"
        ;;

    status)
        echo "📊 K3s Cluster Status:"
        echo ""
        echo "NAS (server):"
        ssh <user>@as6604t-b9cb "ps aux | grep k3s | grep -v grep || echo 'Not running'"
        echo ""
        echo "Workstation (agent):"
        ssh <user>@<gpu-host> "ps aux | grep k3s | grep -v grep || echo 'Not running'"
        ;;

    kubectl)
        shift
        ssh <user>@as6604t-b9cb "cd ~/k3s/bin && ./kubectl.sh $*"
        ;;

    kubeconfig)
        echo "📄 Copying kubeconfig..."
        scp <user>@as6604t-b9cb:~/k3s/data/kubeconfig.yaml ~/.kube/config-k3s
        sed -i.bak 's/127.0.0.1/<nas-host>/g' ~/.kube/config-k3s
        echo "✅ Kubeconfig saved to ~/.kube/config-k3s"
        echo "Use: export KUBECONFIG=~/.kube/config-k3s"
        ;;

    *)
        echo "Usage: $0 {start|stop|status|kubectl|kubeconfig}"
        echo ""
        echo "Examples:"
        echo "  $0 start           # Start the cluster"
        echo "  $0 status          # Check cluster status"
        echo "  $0 kubectl get nodes  # Run kubectl command"
        echo "  $0 kubeconfig      # Get kubeconfig file"
        echo "  $0 stop            # Stop the cluster"
        ;;
esac
EOF

chmod +x manage_k3s_cluster.sh

echo ""
echo "✅ K3s Installation Complete!"
echo ""
echo "🎯 Quick Start:"
echo "1. Start cluster:    ./manage_k3s_cluster.sh start"
echo "2. Get kubeconfig:   ./manage_k3s_cluster.sh kubeconfig"
echo "3. Check nodes:      ./manage_k3s_cluster.sh kubectl get nodes"
echo "4. Stop cluster:     ./manage_k3s_cluster.sh stop"
echo ""
echo "📋 What you now have:"
echo "• K3s server on NAS (control plane)"
echo "• K3s agent on workstation (with GPU labels)"
echo "• No root/systemd required"
echo "• Runs alongside Docker Swarm"
echo ""
echo "🎮 Next: You can deploy GPU workloads to the K3s cluster"
echo "while keeping your Docker Swarm setup for other services!"
