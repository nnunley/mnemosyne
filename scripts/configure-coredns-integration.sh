#!/bin/bash

# Configure CoreDNS integration between NAS, workstation, and K3s cluster
# This script helps integrate the CoreDNS running on your NAS

set -e

echo "🌐 Configuring CoreDNS integration for NAS, workstation, and K3s cluster..."

# Check if CoreDNS is running on NAS
echo "🔍 Checking CoreDNS on NAS (<nas-host>)..."
if nslookup google.com <nas-host> > /dev/null 2>&1; then
    echo "✅ CoreDNS is accessible on NAS at <nas-host>"
else
    echo "❌ CoreDNS not accessible on NAS - please verify it's running on port 53"
    exit 1
fi

# Function to update workstation DNS
configure_workstation_dns() {
    echo "🖥️ Configuring workstation DNS to use NAS CoreDNS..."
    
    # Check current DNS configuration
    echo "📋 Current DNS configuration:"
    scutil --dns | grep "nameserver\[0\]" | head -5
    
    # Create network service configuration for DNS
    echo "🔧 Updating DNS settings..."
    
    # Get the current active network service
    ACTIVE_SERVICE=$(networksetup -listnetworkserviceorder | grep -E "^\([0-9]+\)" | grep -v "Bluetooth" | head -1 | sed 's/^([0-9]*) //')
    
    if [ -n "$ACTIVE_SERVICE" ]; then
        echo "📡 Configuring DNS for network service: $ACTIVE_SERVICE"
        
        # Set DNS servers: NAS CoreDNS first, then fallbacks
        sudo networksetup -setdnsservers "$ACTIVE_SERVICE" <nas-host> 8.8.8.8 1.1.1.1
        
        echo "✅ DNS servers updated for $ACTIVE_SERVICE"
        echo "   Primary: <nas-host> (NAS CoreDNS)"
        echo "   Fallback: 8.8.8.8, 1.1.1.1"
    else
        echo "❌ Could not determine active network service"
        echo "ℹ️ Please manually set DNS servers to: <nas-host>, 8.8.8.8, 1.1.1.1"
    fi
}

# Function to configure K3s CoreDNS
configure_k3s_coredns() {
    echo "☸️ Configuring K3s CoreDNS to use NAS DNS..."
    
    # Create CoreDNS configmap for K3s cluster
    cat > /tmp/coredns-nas-config.yaml << 'EOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: coredns
  namespace: kube-system
data:
  Corefile: |
    .:53 {
        errors
        health {
           lameduck 5s
        }
        ready
        
        # Forward .local and internal domains to NAS CoreDNS
        forward . <nas-host>:53 8.8.8.8 1.1.1.1 {
           max_concurrent 1000
        }
        
        # Special handling for .local domains
        forward local <nas-host>:53
        
        # Cache DNS responses
        cache 30
        
        # Enable loop detection
        loop
        
        # Reload configuration
        reload
        
        # Enable load balancing
        loadbalance
    }
EOF
    
    echo "📝 Created K3s CoreDNS configuration"
    
    # Apply the configuration to K3s
    if command -v kubectl > /dev/null 2>&1; then
        export KUBECONFIG=~/.kube/k3s-workstation-config
        
        echo "🔧 Applying CoreDNS configuration to K3s..."
        kubectl apply -f /tmp/coredns-nas-config.yaml
        
        echo "🔄 Restarting CoreDNS pods..."
        kubectl delete pods -n kube-system -l k8s-app=kube-dns
        
        echo "⏳ Waiting for CoreDNS to restart..."
        kubectl wait --for=condition=ready pod -l k8s-app=kube-dns -n kube-system --timeout=60s
        
        echo "✅ K3s CoreDNS configured to use NAS"
    else
        echo "⚠️ kubectl not found - please apply /tmp/coredns-nas-config.yaml manually"
    fi
}

# Function to test DNS resolution
test_dns_resolution() {
    echo "🧪 Testing DNS resolution..."
    
    # Test from workstation
    echo "📱 Testing from workstation:"
    if nslookup as6604t-b9cb.local > /dev/null 2>&1; then
        echo "   ✅ as6604t-b9cb.local resolves from workstation"
    else
        echo "   ❌ as6604t-b9cb.local does not resolve from workstation"
    fi
    
    # Test from K3s cluster
    if command -v kubectl > /dev/null 2>&1; then
        export KUBECONFIG=~/.kube/k3s-workstation-config
        
        echo "☸️ Testing from K3s cluster:"
        kubectl run dns-test --image=busybox --rm -it --restart=Never -- nslookup as6604t-b9cb.local && echo "   ✅ as6604t-b9cb.local resolves from cluster" || echo "   ❌ as6604t-b9cb.local does not resolve from cluster"
    fi
}

# Function to create /etc/hosts fallback
create_hosts_fallback() {
    echo "📝 Creating /etc/hosts fallback for NAS hostname..."
    
    # Check if entry already exists
    if ! grep -q "as6604t-b9cb.local" /etc/hosts 2>/dev/null; then
        echo "<nas-host> as6604t-b9cb.local" | sudo tee -a /etc/hosts > /dev/null
        echo "✅ Added as6604t-b9cb.local to /etc/hosts as fallback"
    else
        echo "ℹ️ as6604t-b9cb.local already in /etc/hosts"
    fi
}

# Main execution
echo "🚀 Starting CoreDNS integration setup..."

# Step 1: Configure workstation DNS
configure_workstation_dns

# Step 2: Configure K3s CoreDNS  
configure_k3s_coredns

# Step 3: Create hosts file fallback
create_hosts_fallback

# Step 4: Test DNS resolution
test_dns_resolution

echo ""
echo "✅ CoreDNS integration setup complete!"
echo ""
echo "📋 Summary:"
echo "   🖥️ Workstation DNS: Uses NAS CoreDNS (<nas-host>) as primary"
echo "   ☸️ K3s CoreDNS: Forwards to NAS CoreDNS for .local domains"
echo "   📝 /etc/hosts: Fallback entry for as6604t-b9cb.local"
echo "   🌐 Registry: Should now resolve as6604t-b9cb.local:5100"
echo ""
echo "🧪 Test commands:"
echo "   nslookup as6604t-b9cb.local"
echo "   docker pull as6604t-b9cb.local:5100/mercury-diffusion/ray-sedd:stage1-v3"
echo "   kubectl run test --image=as6604t-b9cb.local:5100/mercury-diffusion/ray-sedd:stage1-v3"

# Cleanup temp files
rm -f /tmp/coredns-nas-config.yaml