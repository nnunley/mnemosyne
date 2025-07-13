#!/bin/bash
# Comprehensive training start script with all setup

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}🚀 SEDD Training Setup${NC}"
echo "======================"
echo ""

# Step 1: Check basic connectivity
echo -e "${BLUE}1️⃣ Checking connectivity...${NC}"

# Check workstation
if ssh -o ConnectTimeout=5 <user>@<gpu-host> "echo 'Workstation OK'" >/dev/null 2>&1; then
    echo -e "${GREEN}✅${NC} Workstation (<gpu-host>) reachable"
else
    echo -e "${RED}❌${NC} Cannot reach workstation (<gpu-host>)"
    exit 1
fi

# Check NAS
if ssh -o ConnectTimeout=5 <user>@as6604t-b9cb "echo 'NAS OK'" >/dev/null 2>&1; then
    echo -e "${GREEN}✅${NC} NAS (as6604t-b9cb) reachable"
else
    echo -e "${RED}❌${NC} Cannot reach NAS (as6604t-b9cb)"
    exit 1
fi

# Step 2: Check services
echo ""
echo -e "${BLUE}2️⃣ Checking services...${NC}"

# Check Ray on workstation
if ssh <user>@<gpu-host> "ray status" >/dev/null 2>&1; then
    echo -e "${GREEN}✅${NC} Ray cluster running on workstation"
    GPUS=$(ssh <user>@<gpu-host> "ray status" | grep "GPU" | head -1 | awk '{print $2}')
    echo "   Available GPUs: $GPUS"
else
    echo -e "${YELLOW}⚠️${NC} Ray not running on workstation"
    echo "   Starting Ray..."
    ssh <user>@<gpu-host> "ray start --head --port=10001 --dashboard-port=8265 --num-gpus=2"
fi

# Check MinIO on NAS
if curl -s http://as6604t-b9cb:9000/minio/health/live >/dev/null 2>&1; then
    echo -e "${GREEN}✅${NC} MinIO running on NAS"
else
    echo -e "${YELLOW}⚠️${NC} MinIO not accessible"
    echo "   Please check Docker containers on NAS"
fi

# Step 3: Set up SSH tunnels
echo ""
echo -e "${BLUE}3️⃣ Setting up SSH tunnels...${NC}"

# Kill existing tunnels
pkill -f "ssh.*10001:localhost:10001.*<gpu-host>" 2>/dev/null || true
pkill -f "ssh.*8265:localhost:8265.*<gpu-host>" 2>/dev/null || true

# Create new tunnels
ssh -f -N -L 10001:localhost:10001 <user>@<gpu-host>
ssh -f -N -L 8265:localhost:8265 <user>@<gpu-host>

echo -e "${GREEN}✅${NC} SSH tunnels established"

# Step 4: Test Ray connection
echo ""
echo -e "${BLUE}4️⃣ Testing Ray connection...${NC}"

python3 -c "
import ray
try:
    ray.init('localhost:10001')
    print('✅ Successfully connected to Ray')
    print(f'   CPUs: {ray.available_resources().get('CPU', 0)}')
    print(f'   GPUs: {ray.available_resources().get('GPU', 0)}')
    ray.shutdown()
except Exception as e:
    print(f'❌ Failed to connect to Ray: {e}')
    exit(1)
" || {
    echo -e "${RED}❌${NC} Cannot connect to Ray cluster"
    echo "   Check that SSH tunnels are working"
    exit 1
}

# Step 5: Training options
echo ""
echo -e "${GREEN}✅ Setup complete!${NC}"
echo ""
echo -e "${BLUE}📋 Training Options:${NC}"
echo ""
echo "1. Local training (for testing):"
echo "   python train_local.py --data-path ./data/sample.txt"
echo ""
echo "2. Distributed training with Ray:"
echo "   python train_simple.py --data-path ./data --ray-address localhost:10001"
echo ""
echo "3. Full distributed training:"
echo "   python train_distributed.py --stage 1 --ray-address localhost:10001"
echo ""
echo "4. With monitoring:"
echo "   ./launch_training.sh --stage 1 --data ./data --name my_experiment"
echo "   (Update launch_training.sh to use localhost:10001)"
echo ""
echo -e "${BLUE}🔗 Access Points:${NC}"
echo "• Ray Dashboard: http://localhost:8265"
echo "• MinIO Console: http://as6604t-b9cb:9001"
echo ""
echo -e "${YELLOW}💡 Tip:${NC} Keep this terminal open to maintain SSH tunnels"
