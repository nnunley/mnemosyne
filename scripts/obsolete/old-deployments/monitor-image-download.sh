#!/bin/bash
# Monitor Docker image download progress

# Configuration
WORKER_HOST=${1:-<gpu-host>}
SSH_USER=${2:-ndn}
IMAGE_NAME="rayproject/ray:latest-gpu"
CHECK_INTERVAL=10  # seconds

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'
CLEAR_LINE='\033[2K\r'

echo -e "${BLUE}📥 Monitoring Docker Image Download${NC}"
echo "Host: $WORKER_HOST"
echo "Image: $IMAGE_NAME"
echo "Interval: ${CHECK_INTERVAL}s"
echo "Press Ctrl+C to stop monitoring"
echo ""

# Function to get image status
check_image_status() {
    # Check if image exists
    local image_info=$(ssh -q "$SSH_USER@$WORKER_HOST" "docker images --format '{{.Repository}}:{{.Tag}}|{{.Size}}' | grep -E '^${IMAGE_NAME}' | head -1" 2>/dev/null)

    if [ -n "$image_info" ]; then
        local image_size=$(echo "$image_info" | cut -d'|' -f2)
        echo -e "${GREEN}✅ Image downloaded successfully!${NC}"
        echo "   Size: $image_size"
        return 0
    fi

    # Check if pull is in progress
    local pull_status=$(ssh -q "$SSH_USER@$WORKER_HOST" "docker ps -a --format '{{.Status}}' | grep -i 'pull' | head -1" 2>/dev/null)

    # Check system docker events for pull progress
    local events=$(ssh -q "$SSH_USER@$WORKER_HOST" "docker system events --since '5m ago' --filter event=pull --format '{{.Status}} {{.ID}}' | tail -5" 2>/dev/null)

    # Try to get more detailed progress
    local active_downloads=$(ssh -q "$SSH_USER@$WORKER_HOST" "docker images -a | grep '<none>' | wc -l" 2>/dev/null)

    if [ -n "$pull_status" ] || [ -n "$events" ] || [ "$active_downloads" -gt 0 ]; then
        echo -e "${YELLOW}⏳ Download in progress...${NC}"
        [ -n "$events" ] && echo "   Recent activity: $(echo "$events" | tail -1)"
        [ "$active_downloads" -gt 0 ] && echo "   Intermediate layers: $active_downloads"
        return 1
    else
        echo -e "${BLUE}🔍 No active download detected${NC}"
        echo "   Image may be queued or starting..."
        return 2
    fi
}

# Function to estimate progress from docker system df
check_disk_usage() {
    local df_info=$(ssh -q "$SSH_USER@$WORKER_HOST" "docker system df --format 'Images: {{.Size}}'" 2>/dev/null)
    if [ -n "$df_info" ]; then
        echo "   Docker storage: $df_info"
    fi
}

# Main monitoring loop
start_time=$(date +%s)
iteration=0

while true; do
    iteration=$((iteration + 1))
    current_time=$(date +%s)
    elapsed=$((current_time - start_time))
    elapsed_min=$((elapsed / 60))
    elapsed_sec=$((elapsed % 60))

    echo -e "${BLUE}[$(date '+%H:%M:%S')] Check #$iteration (elapsed: ${elapsed_min}m ${elapsed_sec}s)${NC}"

    if check_image_status; then
        echo ""
        echo -e "${GREEN}🎉 Image ready! You can now start the Ray worker:${NC}"
        echo "ssh $SSH_USER@$WORKER_HOST \"docker-compose -f worker-compose.yml up -d\""

        # Send notifications
        # macOS notification
        if command -v osascript >/dev/null 2>&1; then
            osascript -e "display notification \"Ray GPU image download complete on $WORKER_HOST\" with title \"Docker Image Ready\" sound name \"Glass\""
        fi

        # Terminal bell
        echo -e "\a"

        # Linux desktop notification (if available)
        if command -v notify-send >/dev/null 2>&1; then
            notify-send "Docker Image Ready" "Ray GPU image download complete on $WORKER_HOST"
        fi

        # Voice announcement on macOS
        if command -v say >/dev/null 2>&1; then
            say "Docker image download complete" &
        fi

        # Ask if user wants to start it now
        read -p "Start Ray worker now? (y/N) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            echo "Starting Ray worker..."
            ssh "$SSH_USER@$WORKER_HOST" "docker-compose -f worker-compose.yml up -d"
            if [ $? -eq 0 ]; then
                echo -e "${GREEN}✅ Ray worker started successfully!${NC}"
            else
                echo -e "${RED}❌ Failed to start Ray worker${NC}"
            fi
        fi
        break
    fi

    check_disk_usage
    echo ""

    # Sleep with countdown
    for ((i=CHECK_INTERVAL; i>0; i--)); do
        printf "${CLEAR_LINE}Next check in ${i}s..."
        sleep 1
    done
    printf "${CLEAR_LINE}"
done
