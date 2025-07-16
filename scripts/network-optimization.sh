#!/bin/bash
# Phase 2: Network Optimization
# Configures network for optimal performance

set -e

echo "🌐 Phase 2: Network Optimization"
echo "================================"
echo ""

# Function to check if running with appropriate permissions
check_permissions() {
    if [ "$EUID" -ne 0 ]; then
        echo "⚠️  This script needs to be run with sudo for network configuration"
        echo "   Run: sudo $0"
        exit 1
    fi
}

# Function to test jumbo frame support
test_jumbo_frames() {
    local interface=$1
    echo "🔍 Testing jumbo frame support on $interface..."

    # Get current MTU
    current_mtu=$(ip link show $interface | grep -oP 'mtu \K\d+')
    echo "   Current MTU: $current_mtu"

    # Test if jumbo frames are supported
    # Try setting MTU to 9000 temporarily
    if ip link set dev $interface mtu 9000 2>/dev/null; then
        echo "   ✅ Jumbo frames supported!"
        # Restore original MTU for now
        ip link set dev $interface mtu $current_mtu
        return 0
    else
        echo "   ❌ Jumbo frames not supported on this interface"
        return 1
    fi
}

# Function to enable jumbo frames
enable_jumbo_frames() {
    local interface=$1
    echo "📦 Enabling jumbo frames on $interface..."

    # Set MTU to 9000
    ip link set dev $interface mtu 9000

    # Verify the change
    new_mtu=$(ip link show $interface | grep -oP 'mtu \K\d+')
    if [ "$new_mtu" = "9000" ]; then
        echo "   ✅ Jumbo frames enabled (MTU: 9000)"

        # Make persistent (varies by distro)
        if [ -f /etc/network/interfaces ]; then
            # Debian/Ubuntu
            echo "   📝 Making persistent in /etc/network/interfaces"
            if ! grep -q "mtu 9000" /etc/network/interfaces; then
                sed -i "/iface $interface/a \    mtu 9000" /etc/network/interfaces
            fi
        elif [ -d /etc/sysconfig/network-scripts ]; then
            # RHEL/CentOS
            echo "   📝 Making persistent in /etc/sysconfig/network-scripts/"
            echo "MTU=9000" >> /etc/sysconfig/network-scripts/ifcfg-$interface
        else
            echo "   ⚠️  Please manually configure persistent MTU in your network configuration"
        fi
    else
        echo "   ❌ Failed to enable jumbo frames"
        return 1
    fi
}

# Function to optimize kernel network parameters
optimize_kernel_network() {
    echo "🔧 Optimizing kernel network parameters..."

    # Create sysctl config for network optimization
    cat > /etc/sysctl.d/99-network-optimization.conf << EOF
# Phase 2 Network Optimization for ML Training

# Increase TCP buffer sizes for high-bandwidth transfers
net.core.rmem_max = 134217728
net.core.wmem_max = 134217728
net.ipv4.tcp_rmem = 4096 87380 134217728
net.ipv4.tcp_wmem = 4096 65536 134217728

# Increase netdev budget for packet processing
net.core.netdev_budget = 600
net.core.netdev_max_backlog = 5000

# Enable TCP fast open
net.ipv4.tcp_fastopen = 3

# Optimize for low latency
net.ipv4.tcp_low_latency = 1

# Increase connection tracking limits
net.netfilter.nf_conntrack_max = 1048576
net.nf_conntrack_max = 1048576

# Enable TCP BBR congestion control (if available)
net.core.default_qdisc = fq
net.ipv4.tcp_congestion_control = bbr

# Increase socket buffer sizes
net.core.optmem_max = 65536
EOF

    # Apply settings
    sysctl -p /etc/sysctl.d/99-network-optimization.conf
    echo "   ✅ Kernel network parameters optimized"
}

# Function to create S3 optimization config
create_s3_config() {
    echo "☁️  Creating S3 optimization configuration..."

    # Create optimized S3 config
    cat > /tmp/s3-optimization.sh << 'EOF'
# S3 Connection Optimization for Training
# Source this file in your training scripts

# Connection pooling
export AWS_MAX_ATTEMPTS=3
export AWS_RETRY_MODE=adaptive
export AWS_MAX_CONNECTIONS=100

# S3 transfer optimization
export S3_MAX_BANDWIDTH=10Gb/s
export S3_USE_ACCELERATE_ENDPOINT=false

# Multipart upload settings
export S3_MULTIPART_THRESHOLD=64MB
export S3_MULTIPART_CHUNKSIZE=16MB
export S3_MAX_CONCURRENT_REQUESTS=100

# Request timeouts
export AWS_METADATA_SERVICE_TIMEOUT=5
export AWS_METADATA_SERVICE_NUM_ATTEMPTS=3

# Python-specific S3 optimizations
export BOTO_CORE_MAX_POOL_CONNECTIONS=100

echo "✅ S3 optimization settings loaded"
EOF

    # Copy to appropriate location
    cp /tmp/s3-optimization.sh /opt/s3-optimization.sh
    chmod +x /opt/s3-optimization.sh

    echo "   ✅ S3 configuration created at /opt/s3-optimization.sh"
}

# Function to test network performance
test_network_performance() {
    echo "📊 Testing network performance..."

    # Test latency to common endpoints
    echo "   Testing latency..."

    # Test to workstation
    if ping -c 4 <gpu-host> > /dev/null 2>&1; then
        latency=$(ping -c 4 <gpu-host> | tail -1 | awk -F '/' '{print $5}')
        echo "   📍 Workstation latency: ${latency}ms"
    fi

    # Test to NAS
    if ping -c 4 <nas-host> > /dev/null 2>&1; then
        latency=$(ping -c 4 <nas-host> | tail -1 | awk -F '/' '{print $5}')
        echo "   📍 NAS latency: ${latency}ms"
    fi

    # Test bandwidth (if iperf3 is available)
    if command -v iperf3 &> /dev/null; then
        echo "   📈 Run 'iperf3 -s' on the workstation and 'iperf3 -c <gpu-host>' here to test bandwidth"
    else
        echo "   ℹ️  Install iperf3 for bandwidth testing"
    fi
}

# Main execution
main() {
    echo "🚀 Starting Network Optimization..."
    echo ""

    # Check permissions
    if [ "$1" != "--no-root" ]; then
        check_permissions
    fi

    # Get primary network interface
    PRIMARY_INTERFACE=$(ip route | grep default | awk '{print $5}' | head -n1)
    echo "📡 Primary network interface: $PRIMARY_INTERFACE"
    echo ""

    # Test and enable jumbo frames
    if [ "$1" != "--skip-jumbo" ]; then
        if test_jumbo_frames $PRIMARY_INTERFACE; then
            read -p "Enable jumbo frames? (y/n) " -n 1 -r
            echo
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                enable_jumbo_frames $PRIMARY_INTERFACE
            fi
        fi
    fi
    echo ""

    # Optimize kernel parameters
    if [ "$1" != "--skip-kernel" ]; then
        optimize_kernel_network
    fi
    echo ""

    # Create S3 configuration
    create_s3_config
    echo ""

    # Test network performance
    test_network_performance
    echo ""

    # Summary
    echo "📋 Network Optimization Summary"
    echo "=============================="
    echo "✅ Kernel parameters optimized"
    echo "✅ S3 configuration created"

    current_mtu=$(ip link show $PRIMARY_INTERFACE | grep -oP 'mtu \K\d+')
    if [ "$current_mtu" = "9000" ]; then
        echo "✅ Jumbo frames enabled"
    else
        echo "ℹ️  Jumbo frames not enabled (MTU: $current_mtu)"
    fi

    echo ""
    echo "📝 Next steps:"
    echo "1. Source S3 config in training scripts: source /opt/s3-optimization.sh"
    echo "2. Test network performance with iperf3"
    echo "3. Monitor network metrics during training"
}

# Run main function
main "$@"
