#!/bin/bash
# Simple K3s installation and test

echo "🚀 Simple K3s Installation Test"
echo "==============================="
echo ""

echo "1. Setting up K3s on NAS..."
ssh <user>@as6604t-b9cb "
    cd /volume1/home/norman
    rm -rf k3s
    mkdir -p k3s/bin k3s/data k3s/logs
    cd k3s/bin

    echo 'Downloading K3s binary...'
    curl -L https://github.com/k3s-io/k3s/releases/download/v1.33.1+k3s1/k3s -o k3s
    chmod +x k3s

    echo 'Testing K3s binary...'
    ./k3s --version

    echo 'Binary size:'
    ls -lh k3s
"

echo ""
echo "2. Creating simple startup script..."
ssh <user>@as6604t-b9cb "
    cd /volume1/home/norman/k3s/bin
    cat > start.sh << 'EOF'
#!/bin/bash
echo 'Starting K3s server...'
export K3S_TOKEN='sedd-cluster-token'
./k3s server --data-dir ../data --bind-address 0.0.0.0 --disable traefik &
echo 'K3s started in background. PID:' \$!
EOF
    chmod +x start.sh

    cat > stop.sh << 'EOF'
#!/bin/bash
echo 'Stopping K3s...'
pkill -f k3s
echo 'K3s stopped'
EOF
    chmod +x stop.sh

    echo 'Scripts created:'
    ls -la *.sh
"

echo ""
echo "3. Testing K3s startup..."
ssh <user>@as6604t-b9cb "
    cd /volume1/home/norman/k3s/bin
    echo 'Attempting to start K3s for 10 seconds...'
    timeout 10 ./k3s server --data-dir ../data --bind-address 0.0.0.0 --disable traefik --token sedd-cluster-token || echo 'Timeout (expected)'

    echo 'Checking if K3s created any files:'
    ls -la ../data/ 2>/dev/null || echo 'No data directory created'
"

echo ""
echo "4. Setting up workstation agent..."
ssh <user>@<gpu-host> "
    mkdir -p ~/k3s
    cd ~/k3s

    echo 'Downloading K3s for workstation...'
    curl -L https://github.com/k3s-io/k3s/releases/download/v1.33.1+k3s1/k3s -o k3s
    chmod +x k3s

    echo 'Testing workstation K3s:'
    ./k3s --version
"

echo ""
echo "✅ K3s Installation Complete!"
echo ""
echo "🧪 To test the cluster:"
echo "1. Start server:   ssh <user>@as6604t-b9cb 'cd k3s/bin && ./start.sh'"
echo "2. Check status:   ssh <user>@as6604t-b9cb 'ps aux | grep k3s'"
echo "3. Stop server:    ssh <user>@as6604t-b9cb 'cd k3s/bin && ./stop.sh'"
echo ""
echo "📍 Files created:"
echo "• NAS: /volume1/home/norman/k3s/bin/k3s"
echo "• Workstation: ~/k3s/k3s"
