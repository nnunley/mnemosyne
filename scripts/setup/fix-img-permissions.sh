#!/usr/bin/env bash
# Fix img/nsenter permission issues

set -e

# Load cluster configuration
source "$(dirname "$0")/../../.env.cluster"

echo "🔧 Fixing img/nsenter permissions"
echo "================================="
echo ""

ssh "${LINUX_SSH}" bash << 'EOF'
# 1. Check current kernel settings
echo "1️⃣ Current kernel settings:"
echo "Unprivileged userns clone: $(cat /proc/sys/kernel/unprivileged_userns_clone 2>/dev/null || echo 'not found')"
echo "User namespaces: $(cat /proc/sys/user/max_user_namespaces 2>/dev/null || echo 'not found')"

# 2. Check AppArmor status
echo -e "\n2️⃣ AppArmor status:"
if command -v aa-status &> /dev/null; then
    sudo aa-status --enabled && echo "AppArmor is enabled" || echo "AppArmor is disabled"
else
    echo "AppArmor not installed"
fi

# 3. Set up proper permissions for img
echo -e "\n3️⃣ Setting up img workaround:"

# Create a rootless runtime directory
mkdir -p ~/.local/share/img
mkdir -p ~/.config/img

# Create img config to work around the issue
cat > ~/.config/img/config.json << 'IMGCONFIG'
{
  "insecure-registries": ["<gpu-host>:32000"],
  "experimental": true
}
IMGCONFIG

# 4. Try alternative: use img in a user namespace
echo -e "\n4️⃣ Testing img with unshare:"
# Run img inside a user namespace to avoid nsenter issues
unshare --user --map-root-user ~/.local/bin/img ls 2>&1 || echo "unshare method failed"

# 5. Alternative fix: use systemd-run (if available)
echo -e "\n5️⃣ Testing with systemd-run:"
if command -v systemd-run &> /dev/null; then
    systemd-run --uid=$(id -u) --gid=$(id -g) --scope ~/.local/bin/img ls 2>&1 || echo "systemd-run method failed"
else
    echo "systemd-run not available"
fi

# 6. Final option: Create a wrapper script
echo -e "\n6️⃣ Creating img wrapper script:"
cat > ~/.local/bin/img-rootless << 'WRAPPER'
#!/bin/bash
# Wrapper to run img in rootless mode
exec unshare --user --map-root-user ~/.local/bin/img "$@"
WRAPPER
chmod +x ~/.local/bin/img-rootless

# Test the wrapper
echo "Testing img-rootless wrapper:"
~/.local/bin/img-rootless version
EOF

echo ""
echo "✅ Fixes applied!"
echo ""
echo "🔍 To use img, try one of these:"
echo "1. unshare --user --map-root-user ~/.local/bin/img <command>"
echo "2. ~/.local/bin/img-rootless <command>"
echo "3. If those fail, you may need to:"
echo "   - Enable user namespaces: sudo sysctl kernel.unprivileged_userns_clone=1"
echo "   - Or disable AppArmor for img: sudo aa-complain /usr/bin/img"
