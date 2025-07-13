#!/bin/bash
# Set up Docker Swarm cluster with NAS + Workstation

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}🚀 Setting up Docker Swarm Cluster${NC}"
echo "=================================="
echo "NAS (as6604t-b9cb): Swarm manager"
echo "Workstation (<gpu-host>): Worker node with GPUs"
echo ""

# Configuration
NAS_HOST="as6604t-b9cb"
NAS_USER="norman"
WORKER_HOST="<gpu-host>"
WORKER_USER="ndn"

echo -e "${BLUE}1️⃣ Checking connectivity${NC}"

# Test SSH connections
if ! ssh -o ConnectTimeout=5 "$NAS_USER@$NAS_HOST" "echo 'NAS reachable'"; then
    echo -e "${RED}❌${NC} Cannot reach NAS ($NAS_HOST)"
    exit 1
fi

if ! ssh -o ConnectTimeout=5 "$WORKER_USER@$WORKER_HOST" "echo 'Workstation reachable'"; then
    echo -e "${RED}❌${NC} Cannot reach workstation ($WORKER_HOST)"
    exit 1
fi

echo -e "${GREEN}✅${NC} Both hosts reachable"

echo -e "${BLUE}2️⃣ Initializing Docker Swarm on NAS${NC}"

# Get NAS IP address (BusyBox compatible)
NAS_IP=$(ssh "$NAS_USER@$NAS_HOST" "ip route get 1 | head -1 | awk '{print \$7}' || ifconfig | grep 'inet addr' | grep -v '127.0.0.1' | head -1 | awk '{print \$2}' | cut -d: -f2")
echo "NAS IP: $NAS_IP"

if [ -z "$NAS_IP" ]; then
    echo -e "${RED}❌${NC} Could not determine NAS IP address"
    exit 1
fi

# Initialize swarm if not already done
echo "Checking if swarm is already initialized..."
SWARM_STATUS=$(ssh "$NAS_USER@$NAS_HOST" "docker info --format '{{.Swarm.LocalNodeState}}' 2>/dev/null || echo 'inactive'")

if [ "$SWARM_STATUS" = "active" ]; then
    echo "Swarm already initialized"
    SWARM_TOKEN=$(ssh "$NAS_USER@$NAS_HOST" "docker swarm join-token worker -q")
else
    echo "Initializing new swarm..."
    ssh "$NAS_USER@$NAS_HOST" "docker swarm init --advertise-addr $NAS_IP"
    SWARM_TOKEN=$(ssh "$NAS_USER@$NAS_HOST" "docker swarm join-token worker -q")
fi

echo -e "${GREEN}✅${NC} Swarm initialized on NAS"
echo "Join token: ${SWARM_TOKEN:0:20}..."

echo -e "${BLUE}3️⃣ Joining workstation to swarm${NC}"

# Join workstation to swarm
ssh "$WORKER_USER@$WORKER_HOST" "
    # Leave existing swarm if any
    docker swarm leave --force 2>/dev/null || true

    # Join the swarm
    docker swarm join --token $SWARM_TOKEN $NAS_IP:2377
"

echo -e "${GREEN}✅${NC} Workstation joined swarm"

echo -e "${BLUE}4️⃣ Labeling nodes${NC}"

# Label nodes for placement
ssh "$NAS_USER@$NAS_HOST" "
    # Label NAS node for storage services
    docker node update --label-add role=storage \$(docker node ls --filter role=manager -q)

    # Label workstation for GPU workloads
    WORKER_ID=\$(docker node ls --filter role=worker -q)
    docker node update --label-add role=compute \$WORKER_ID
    docker node update --label-add gpu=true \$WORKER_ID
    docker node update --label-add gpu.count=2 \$WORKER_ID
"

echo -e "${GREEN}✅${NC} Nodes labeled"

echo -e "${BLUE}5️⃣ Creating overlay networks${NC}"

# Create overlay networks
ssh "$NAS_USER@$NAS_HOST" "
    # Create networks for different services
    docker network create --driver overlay --attachable sedd-backend || true
    docker network create --driver overlay --attachable sedd-training || true
    docker network create --driver overlay --attachable monitoring || true
"

echo -e "${GREEN}✅${NC} Overlay networks created"

echo -e "${BLUE}6️⃣ Setting up shared storage${NC}"

# Create directories on NAS for shared storage
ssh "$NAS_USER@$NAS_HOST" "
    mkdir -p /volume1/sedd-data/{datasets,checkpoints,models,logs}
    mkdir -p /volume1/monitoring/{prometheus,grafana}
    chmod -R 755 /volume1/sedd-data /volume1/monitoring
"

echo -e "${GREEN}✅${NC} Shared storage configured"

# Show cluster status
echo ""
echo -e "${GREEN}✅ Docker Swarm Cluster Setup Complete!${NC}"
echo ""
echo -e "${BLUE}📊 Cluster Status:${NC}"
ssh "$NAS_USER@$NAS_HOST" "docker node ls"

echo ""
echo -e "${BLUE}🌐 Networks:${NC}"
ssh "$NAS_USER@$NAS_HOST" "docker network ls --filter driver=overlay"

echo ""
echo -e "${BLUE}📂 Storage:${NC}"
echo "Shared data: /volume1/sedd-data on NAS"
echo "Monitoring: /volume1/monitoring on NAS"

echo ""
echo -e "${BLUE}📋 Next Steps:${NC}"
echo "1. Deploy SEDD training stack:"
echo "   ./deploy_swarm_stack.sh"
echo ""
echo "2. Monitor services:"
echo "   ssh $NAS_USER@$NAS_HOST docker service ls"
echo ""
echo "3. View logs:"
echo "   ssh $NAS_USER@$NAS_HOST docker service logs sedd_ray-head"
echo ""
echo "4. Access services:"
echo "   MinIO Console: http://$NAS_HOST:9001"
echo "   Ray Dashboard: http://$WORKER_HOST:8265"
echo "   Grafana: http://$NAS_HOST:3000"
