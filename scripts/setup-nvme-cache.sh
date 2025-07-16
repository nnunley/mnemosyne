#!/bin/bash
# Phase 2: Setup NVMe Cache on Existing Disk
# Handles exotic partitioning and NixOS setups

set -e

echo "🔍 Phase 2: NVMe Dataset Cache Setup"
echo "===================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to check if running with appropriate permissions
check_permissions() {
    if [ "$EUID" -ne 0 ]; then
        echo -e "${RED}❌ This script needs to be run with sudo${NC}"
        echo "   Run: sudo $0"
        exit 1
    fi
}

# Function to list available disks and partitions
list_disks() {
    echo -e "${YELLOW}📀 Available disks and partitions:${NC}"
    echo ""

    # Show all disks with their sizes
    lsblk -d -o NAME,SIZE,TYPE,MODEL
    echo ""

    # Show detailed partition info
    echo -e "${YELLOW}📊 Partition details:${NC}"
    lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,LABEL
    echo ""

    # Show NVMe specific devices
    if ls /dev/nvme* >/dev/null 2>&1; then
        echo -e "${YELLOW}💾 NVMe devices found:${NC}"
        ls -la /dev/nvme* | grep -E "nvme[0-9]n[0-9]"
        echo ""
    fi
}

# Function to check if partition has NixOS
check_nixos_partition() {
    local partition=$1

    # Try to identify filesystem type
    fs_type=$(blkid -o value -s TYPE "$partition" 2>/dev/null || echo "unknown")

    # Mount temporarily to check
    temp_mount="/mnt/temp_check_$$"
    mkdir -p "$temp_mount"

    if mount -o ro "$partition" "$temp_mount" 2>/dev/null; then
        # Check for NixOS indicators
        if [ -d "$temp_mount/nix" ] || [ -f "$temp_mount/etc/nixos/configuration.nix" ]; then
            echo "true"
        else
            echo "false"
        fi
        umount "$temp_mount" 2>/dev/null
    else
        echo "false"
    fi

    rmdir "$temp_mount" 2>/dev/null
    return 0
}

# Function to create cache directory on existing partition
create_cache_on_partition() {
    local partition=$1
    local mount_point=$2

    echo -e "${GREEN}🔧 Setting up cache on $partition${NC}"

    # Create mount point
    mkdir -p "$mount_point"

    # Get filesystem type
    fs_type=$(blkid -o value -s TYPE "$partition" 2>/dev/null || echo "unknown")
    echo "   Filesystem: $fs_type"

    # Mount the partition
    if mount "$partition" "$mount_point"; then
        echo -e "${GREEN}   ✅ Mounted $partition to $mount_point${NC}"

        # Create dataset cache directory
        cache_dir="$mount_point/ml-dataset-cache"
        mkdir -p "$cache_dir"
        chmod 777 "$cache_dir"  # Allow all users to access

        echo -e "${GREEN}   ✅ Created cache directory: $cache_dir${NC}"

        # Create symlink for easier access
        ln -sf "$cache_dir" /fast/dataset-cache 2>/dev/null || true

        return 0
    else
        echo -e "${RED}   ❌ Failed to mount $partition${NC}"
        return 1
    fi
}

# Function to find suitable partition
find_suitable_partition() {
    echo -e "${YELLOW}🔍 Searching for suitable NVMe partition...${NC}"

    # Look for NVMe devices
    for device in /dev/nvme*n*p*; do
        [ -e "$device" ] || continue

        echo "   Checking $device..."

        # Skip if already mounted
        if mount | grep -q "$device"; then
            mount_point=$(mount | grep "$device" | awk '{print $3}')
            echo "     Already mounted at: $mount_point"

            # Check if we can use existing mount
            if [ -w "$mount_point" ]; then
                echo -e "${GREEN}     ✅ Can use existing mount${NC}"
                cache_dir="$mount_point/ml-dataset-cache"
                mkdir -p "$cache_dir"
                echo -e "${GREEN}     ✅ Created cache at: $cache_dir${NC}"
                return 0
            fi
            continue
        fi

        # Check if it's a NixOS partition
        if [ "$(check_nixos_partition "$device")" = "true" ]; then
            echo "     Contains NixOS installation"
            read -p "     Use this partition anyway? (y/n) " -n 1 -r
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                continue
            fi
        fi

        # Try to use this partition
        if create_cache_on_partition "$device" "/mnt/nvme-cache"; then
            return 0
        fi
    done

    echo -e "${RED}❌ No suitable NVMe partition found${NC}"
    return 1
}

# Function to create alternative cache location
create_alternative_cache() {
    echo -e "${YELLOW}🔄 Creating alternative cache location...${NC}"

    # Option 1: Use existing fast storage
    if [ -d "/var" ] && [ -w "/var" ]; then
        cache_dir="/var/ml-dataset-cache"
        mkdir -p "$cache_dir"
        chmod 777 "$cache_dir"

        # Create symlink
        mkdir -p /fast
        ln -sf "$cache_dir" /fast/dataset-cache

        echo -e "${GREEN}✅ Created cache at: $cache_dir${NC}"
        return 0
    fi

    # Option 2: Use home directory
    cache_dir="$HOME/ml-dataset-cache"
    mkdir -p "$cache_dir"

    # Create symlink
    sudo mkdir -p /fast
    sudo ln -sf "$cache_dir" /fast/dataset-cache

    echo -e "${GREEN}✅ Created cache at: $cache_dir${NC}"
    echo -e "${YELLOW}⚠️  Note: This is not on NVMe, performance may be lower${NC}"
}

# Function to update Kubernetes configuration
update_k8s_config() {
    local cache_path=$1

    echo -e "${YELLOW}📝 Updating Kubernetes configuration...${NC}"

    # Update the PersistentVolume path
    cat > /tmp/dataset-cache-pv-patch.yaml << EOF
spec:
  hostPath:
    path: "$cache_path"
EOF

    # Apply if kubectl is available
    if command -v kubectl &> /dev/null; then
        if kubectl patch pv dataset-cache --patch-file=/tmp/dataset-cache-pv-patch.yaml 2>/dev/null; then
            echo -e "${GREEN}   ✅ Updated PersistentVolume path${NC}"
        else
            echo "   ℹ️  PersistentVolume not found or not updatable"
        fi
    fi

    # Save configuration for reference
    cat > /tmp/dataset-cache-config.sh << EOF
#!/bin/bash
# Dataset cache configuration
export DATASET_CACHE_PATH="$cache_path"
export DATASET_CACHE_SIZE="100G"
echo "Dataset cache configured at: \$DATASET_CACHE_PATH"
EOF

    cp /tmp/dataset-cache-config.sh /opt/dataset-cache-config.sh
    chmod +x /opt/dataset-cache-config.sh

    echo -e "${GREEN}   ✅ Configuration saved to /opt/dataset-cache-config.sh${NC}"
}

# Function to test cache performance
test_cache_performance() {
    local cache_path=$1

    echo -e "${YELLOW}📊 Testing cache performance...${NC}"

    # Create test file
    test_file="$cache_path/performance_test_$$"

    # Test write speed
    echo "   Testing write speed..."
    dd if=/dev/zero of="$test_file" bs=1G count=1 oflag=direct 2>&1 | grep -oP '\d+\.\d+ [MG]B/s'

    # Test read speed
    echo "   Testing read speed..."
    dd if="$test_file" of=/dev/null bs=1G count=1 iflag=direct 2>&1 | grep -oP '\d+\.\d+ [MG]B/s'

    # Cleanup
    rm -f "$test_file"
}

# Main execution
main() {
    echo -e "${GREEN}🚀 Starting NVMe Dataset Cache Setup${NC}"
    echo ""

    # Check permissions
    check_permissions

    # List available disks
    list_disks

    # Try to find and use NVMe partition
    cache_path=""

    echo ""
    echo "Options:"
    echo "1. Automatically find and use available NVMe partition"
    echo "2. Manually specify a partition"
    echo "3. Use alternative storage location (non-NVMe)"
    echo ""

    read -p "Select option (1-3): " -n 1 -r option
    echo
    echo ""

    case $option in
        1)
            if find_suitable_partition; then
                cache_path=$(readlink -f /fast/dataset-cache 2>/dev/null || echo "/mnt/nvme-cache/ml-dataset-cache")
            else
                echo "Falling back to alternative storage..."
                create_alternative_cache
                cache_path=$(readlink -f /fast/dataset-cache)
            fi
            ;;
        2)
            read -p "Enter partition path (e.g., /dev/nvme0n1p3): " partition
            read -p "Enter mount point (e.g., /mnt/nvme-cache): " mount_point

            if create_cache_on_partition "$partition" "$mount_point"; then
                cache_path="$mount_point/ml-dataset-cache"
            else
                echo "Failed to use specified partition"
                exit 1
            fi
            ;;
        3)
            create_alternative_cache
            cache_path=$(readlink -f /fast/dataset-cache)
            ;;
        *)
            echo "Invalid option"
            exit 1
            ;;
    esac

    echo ""

    # Update configurations
    if [ -n "$cache_path" ]; then
        update_k8s_config "$cache_path"

        # Test performance
        echo ""
        test_cache_performance "$cache_path"

        # Create cache structure
        echo ""
        echo -e "${YELLOW}📁 Creating cache directory structure...${NC}"
        mkdir -p "$cache_path"/{datasets,checkpoints,temp}

        # Summary
        echo ""
        echo -e "${GREEN}✅ Dataset Cache Setup Complete!${NC}"
        echo "=============================="
        echo "Cache location: $cache_path"
        echo "Symlink: /fast/dataset-cache -> $cache_path"
        echo ""
        echo "Next steps:"
        echo "1. Update training scripts to use: $cache_path"
        echo "2. Run cache warming: python -m src.data.cached_dataloader"
        echo "3. Monitor disk usage: df -h $cache_path"

        # Add to fstab for persistence
        echo ""
        read -p "Add to /etc/fstab for automatic mounting? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            # Get mount details
            if mount | grep -q "$cache_path"; then
                device=$(mount | grep "$cache_path" | awk '{print $1}')
                fs_type=$(mount | grep "$cache_path" | awk '{print $5}')
                mount_point=$(dirname "$cache_path")

                # Add to fstab if not already there
                if ! grep -q "$device" /etc/fstab; then
                    echo "# ML Dataset Cache" >> /etc/fstab
                    echo "$device $mount_point $fs_type defaults,nofail 0 2" >> /etc/fstab
                    echo -e "${GREEN}✅ Added to /etc/fstab${NC}"
                else
                    echo "   Already in /etc/fstab"
                fi
            fi
        fi
    fi
}

# Run main function
main "$@"
