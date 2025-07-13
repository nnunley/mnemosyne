#!/bin/bash
# Test K3s installation on ASUS Lockerstor NAS

echo "🚀 Testing K3s Installation on ASUS Lockerstor NAS"
echo "=================================================="
echo ""

# Check prerequisites
echo "1. Checking prerequisites..."
ssh <user>@as6604t-b9cb "
    echo 'System info:'
    echo '  CPU: '$(cat /proc/cpuinfo | grep 'model name' | head -1 | cut -d: -f2)
    echo '  Kernel: '$(uname -r)
    echo '  Arch: '$(uname -m)
    echo '  Memory: '$(cat /proc/meminfo | grep MemTotal | awk '{print \$2/1024/1024 \"GB\"}')
    echo ''
    echo 'Required kernel features:'
    echo '  cgroups: '$(mount | grep cgroup | wc -l)' mounted'
    echo '  overlay fs: '$(grep overlay /proc/filesystems || echo 'not found')
    echo '  bridge: '$(lsmod | grep bridge || echo 'not loaded')
    echo ''
    echo 'Network setup:'
    echo '  iptables: '$(which iptables || echo 'not found')
    echo '  curl: '$(which curl || echo 'not found')
"

echo ""
echo "2. Testing K3s download..."
ssh <user>@as6604t-b9cb "
    cd /tmp
    echo 'Downloading K3s installer...'
    curl -sfL https://get.k3s.io > k3s-install.sh
    if [ \$? -eq 0 ]; then
        echo '✅ Download successful'
        echo 'Script size: '$(wc -c < k3s-install.sh)' bytes'

        echo ''
        echo 'Checking script requirements...'
        grep -E '(systemd|systemctl|selinux)' k3s-install.sh | head -5 || echo 'No systemd requirements found'

        echo ''
        echo 'Would install to:'
        grep -E 'INSTALL_K3S_BIN_DIR' k3s-install.sh | head -1 || echo '/usr/local/bin (default)'
    else
        echo '❌ Download failed'
    fi
"

echo ""
echo "3. Manual binary download test..."
ssh <user>@as6604t-b9cb "
    cd /tmp
    echo 'Testing direct binary download...'
    K3S_VERSION=\$(curl -s https://api.github.com/repos/k3s-io/k3s/releases/latest | grep 'tag_name' | cut -d'\"' -f4)
    echo 'Latest K3s version: '\$K3S_VERSION

    # Try to download the binary
    ARCH=\$(uname -m)
    case \$ARCH in
        x86_64) K3S_ARCH='amd64' ;;
        aarch64) K3S_ARCH='arm64' ;;
        armv7l) K3S_ARCH='arm' ;;
        *) K3S_ARCH=\$ARCH ;;
    esac

    echo 'Architecture: '\$ARCH' -> '\$K3S_ARCH

    K3S_URL=\"https://github.com/k3s-io/k3s/releases/download/\${K3S_VERSION}/k3s\"
    if [ \"\$K3S_ARCH\" != \"amd64\" ]; then
        K3S_URL=\"https://github.com/k3s-io/k3s/releases/download/\${K3S_VERSION}/k3s-\${K3S_ARCH}\"
    fi

    echo 'Download URL: '\$K3S_URL
    curl -L \$K3S_URL -o k3s-binary

    if [ \$? -eq 0 ] && [ -f k3s-binary ]; then
        echo '✅ Binary download successful'
        echo 'Size: '$(ls -lh k3s-binary | awk '{print \$5}')
        chmod +x k3s-binary
        echo 'Testing binary...'
        ./k3s-binary --version 2>/dev/null | head -3 || echo 'Binary test failed'
    else
        echo '❌ Binary download failed'
    fi
"

echo ""
echo "4. Alternative: K0s test..."
ssh <user>@as6604t-b9cb "
    cd /tmp
    echo 'Testing K0s (alternative lightweight K8s)...'
    K0S_VERSION=\$(curl -s https://api.github.com/repos/k0sproject/k0s/releases/latest | grep 'tag_name' | cut -d'\"' -f4)
    echo 'Latest K0s version: '\$K0S_VERSION

    ARCH=\$(uname -m)
    K0S_URL=\"https://github.com/k0sproject/k0s/releases/download/\${K0S_VERSION}/k0s-\${K0S_VERSION}-\${ARCH}\"
    echo 'Download URL: '\$K0S_URL

    curl -L \$K0S_URL -o k0s-binary
    if [ \$? -eq 0 ] && [ -f k0s-binary ]; then
        echo '✅ K0s binary download successful'
        chmod +x k0s-binary
        ./k0s-binary version 2>/dev/null || echo 'K0s binary test failed'
    else
        echo '❌ K0s download failed'
    fi
"

echo ""
echo "5. System limitations check..."
ssh <user>@as6604t-b9cb "
    echo 'Checking for potential blockers:'
    echo ''
    echo 'Root access:'
    id | grep uid=0 && echo '✅ Running as root' || echo '❌ Not root (may need sudo)'
    echo ''
    echo 'Systemd:'
    which systemctl && echo '✅ systemd available' || echo '❌ No systemd (will need manual service management)'
    echo ''
    echo 'Write permissions:'
    test -w /usr/local/bin && echo '✅ Can write to /usr/local/bin' || echo '❌ Cannot write to /usr/local/bin'
    echo ''
    echo 'Available init system:'
    ps -p 1 -o comm= || echo 'Unknown init system'
"

echo ""
echo "📋 Summary:"
echo ""
echo "Based on this test, we can determine:"
echo "• Whether K3s/K0s binaries can run on your NAS"
echo "• What system limitations exist"
echo "• Whether manual installation is possible"
echo ""
echo "If successful, we could set up a hybrid cluster with:"
echo "• K3s server on NAS (control plane)"
echo "• K3s agent on workstation (with GPUs)"
echo "• Shared storage via NAS"
