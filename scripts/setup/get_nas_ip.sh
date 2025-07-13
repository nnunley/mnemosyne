#!/bin/bash
# Get NAS IP address using different methods

echo "🔍 Discovering NAS IP address..."
echo ""

# Method 1: Try different BusyBox-compatible commands
echo "Method 1: Network interface info"
ssh <user>@as6604t-b9cb "
    echo 'Available interfaces:'
    ip addr show 2>/dev/null || ifconfig 2>/dev/null || echo 'ip/ifconfig not available'
    echo ''
    echo 'Trying to find primary IP:'
    ip route get 8.8.8.8 2>/dev/null | head -1 | awk '{print \$7}' ||
    ifconfig | grep 'inet ' | grep -v '127.0.0.1' | head -1 | awk '{print \$2}' | cut -d: -f2 2>/dev/null ||
    echo 'Could not determine IP automatically'
"

echo ""
echo "Method 2: From local machine (ping resolution)"
ping -c 1 as6604t-b9cb 2>/dev/null | head -1 | sed 's/.*(\([^)]*\)).*/\1/' | grep -o '[0-9]*\.[0-9]*\.[0-9]*\.[0-9]*' || echo "Ping resolution failed"

echo ""
echo "Method 3: DNS lookup"
nslookup as6604t-b9cb 2>/dev/null | grep "Address" | tail -1 | awk '{print $2}' || echo "DNS lookup failed"

echo ""
echo "Method 4: Docker context (if available)"
ssh <user>@as6604t-b9cb "
    docker info 2>/dev/null | grep 'Node Address' | awk '{print \$3}' 2>/dev/null || echo 'Docker info not available'
"

echo ""
echo "💡 Choose one of the IP addresses above for the swarm setup"
