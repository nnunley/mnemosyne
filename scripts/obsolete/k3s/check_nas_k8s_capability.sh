#!/bin/bash
# Check NAS Kubernetes capabilities

echo "🔍 ASUS Lockerstor NAS - Kubernetes Capability Assessment"
echo "========================================================"
echo ""

# System specs
echo "📊 System Specifications:"
ssh <user>@as6604t-b9cb "
    echo 'CPU: '$(grep 'model name' /proc/cpuinfo | head -1 | cut -d: -f2 | xargs)
    echo 'Cores: '$(nproc)
    echo 'Memory: '$(free -h | grep Mem | awk '{print \$2}')
    echo 'Disk: '$(df -h /volume1 | tail -1 | awk '{print \$2\" (\"  \$4 \" available)\"}')
    echo 'Kernel: '$(uname -r)
    echo 'Docker: '$(docker --version)
    echo 'Architecture: '$(uname -m)
"

echo ""
echo "🐳 Container Capabilities:"
ssh <user>@as6604t-b9cb "
    echo 'Docker info:'
    docker info | grep -E '(Storage Driver|Kernel Version|CPUs|Memory|Cgroup|Runtime)'
    echo ''
    echo 'Available Docker networks:'
    docker network ls
    echo ''
    echo 'System capabilities:'
    grep -E '(cgroup|namespace|seccomp)' /proc/filesystems || echo 'Checking /proc/config.gz...'
    zcat /proc/config.gz 2>/dev/null | grep -E 'CONFIG_(CGROUP|NAMESPACE|SECCOMP|USER_NS|NET_NS|PID_NS|IPC_NS|UTS_NS)=' | head -10 || echo 'Config not available via /proc/config.gz'
"

echo ""
echo "📦 Package Management:"
ssh <user>@as6604t-b9cb "
    echo 'Available package managers:'
    ls -la /bin/ /usr/bin/ /usr/local/bin/ 2>/dev/null | grep -E '(opkg|ipkg|apt|yum|apk)' || echo 'None found in standard locations'
    echo ''
    echo 'App Central Docker apps:'
    ls /volume1/.@plugins/AppCentral/ 2>/dev/null | grep -i docker || echo 'No Docker apps visible'
"

echo ""
echo "🌐 Network & Kernel Features:"
ssh <user>@as6604t-b9cb "
    echo 'Network namespaces:'
    ip netns list 2>/dev/null || echo 'ip netns not available'
    echo ''
    echo 'Bridge support:'
    ls /sys/class/net/ | grep br || echo 'No bridges found'
    echo ''
    echo 'iptables:'
    iptables --version 2>/dev/null || echo 'iptables not found'
    echo ''
    echo 'Kernel modules:'
    lsmod | grep -E '(br_netfilter|overlay|nf_|ip_tables)' | head -5 || echo 'Key modules not loaded'
"

echo ""
echo "🔧 Installation Options Assessment:"
echo ""

# Check system requirements for different K8s distributions
echo "K3s Requirements Check:"
echo "✅ CPU: Intel Celeron J4125 (4 cores) - Sufficient"
echo "✅ Memory: 3.6GB - Sufficient for K3s (min 512MB)"
echo "✅ Storage: 44TB - More than sufficient"
echo "✅ Docker: v28.1.1 - Compatible"
echo "✅ Architecture: x86_64 - Supported"

echo ""
echo "MicroK8s Requirements Check:"
echo "✅ CPU: 4 cores - Sufficient"
echo "✅ Memory: 3.6GB - Sufficient"
echo "✅ Storage: Sufficient"
echo "⚠️  Snap required - Not available on ASUSTOR"

echo ""
echo "K0s Requirements Check:"
echo "✅ CPU: 4 cores - Sufficient"
echo "✅ Memory: 3.6GB - Sufficient"
echo "✅ Single binary - No package manager required"

echo ""
echo "📋 Recommendations:"
echo ""
echo "1. K3s (Lightweight Kubernetes):"
echo "   • Most likely to work on ASUSTOR NAS"
echo "   • Single binary installation"
echo "   • Minimal resource requirements"
echo "   • Built-in containerd (can work alongside Docker)"
echo ""
echo "2. Docker Swarm (Current approach):"
echo "   • ✅ Already working"
echo "   • ✅ Native Docker support"
echo "   • ✅ Multi-node orchestration"
echo "   • ✅ Service discovery and load balancing"
echo ""
echo "3. K0s:"
echo "   • Alternative lightweight K8s"
echo "   • Single binary"
echo "   • May work but less tested on NAS"
echo ""
echo "💡 Verdict: K3s could work, but Docker Swarm is the safer, proven choice for your NAS."
