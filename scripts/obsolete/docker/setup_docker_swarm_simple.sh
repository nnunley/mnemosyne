#!/bin/bash
# Simple Docker Swarm setup for NAS + Workstation

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}🚀 Simple Docker Swarm Setup${NC}"
echo "============================="
echo ""

# Configuration
NAS_HOST="as6604t-b9cb"
NAS_USER="norman"
WORKER_HOST="<gpu-host>"
WORKER_USER="ndn"

echo -e "${BLUE}1️⃣ Manual IP Discovery${NC}"

# Get NAS IP manually
echo "Please provide the NAS IP address:"
echo "You can find it by running: ssh $NAS_USER@$NAS_HOST 'ip addr show'"
read -p "NAS IP address: " NAS_IP

if [ -z "$NAS_IP" ]; then
    echo -e "${RED}❌${NC} IP address required"
    exit 1
fi

echo "Using NAS IP: $NAS_IP"

echo -e "${BLUE}2️⃣ Setting up Swarm on NAS${NC}"

# Check if swarm exists, if not create it
ssh "$NAS_USER@$NAS_HOST" "
    if docker node ls 2>/dev/null | grep -q 'Leader'; then
        echo 'Swarm already exists'
    else
        echo 'Creating new swarm...'
        docker swarm init --advertise-addr $NAS_IP
    fi
"

# Get join token
SWARM_TOKEN=$(ssh "$NAS_USER@$NAS_HOST" "docker swarm join-token worker -q")
echo "Join token obtained"

echo -e "${BLUE}3️⃣ Joining workstation to swarm${NC}"

# Join workstation to swarm
ssh "$WORKER_USER@$WORKER_HOST" "
    # Leave any existing swarm
    docker swarm leave --force 2>/dev/null || true

    # Join the new swarm
    docker swarm join --token $SWARM_TOKEN $NAS_IP:2377
"

echo -e "${BLUE}4️⃣ Configuring node labels${NC}"

# Add labels to nodes
ssh "$NAS_USER@$NAS_HOST" "
    # Get node IDs
    MANAGER_ID=\$(docker node ls --filter role=manager -q)
    WORKER_ID=\$(docker node ls --filter role=worker -q)

    # Label manager node (NAS)
    docker node update --label-add role=storage \$MANAGER_ID
    docker node update --label-add type=nas \$MANAGER_ID

    # Label worker node (Workstation)
    docker node update --label-add role=compute \$WORKER_ID
    docker node update --label-add gpu=true \$WORKER_ID
    docker node update --label-add gpu.count=2 \$WORKER_ID
    docker node update --label-add type=workstation \$WORKER_ID
"

echo -e "${BLUE}5️⃣ Creating networks${NC}"

# Create overlay networks
ssh "$NAS_USER@$NAS_HOST" "
    docker network create --driver overlay --attachable sedd-backend 2>/dev/null || echo 'Network sedd-backend already exists'
    docker network create --driver overlay --attachable sedd-training 2>/dev/null || echo 'Network sedd-training already exists'
    docker network create --driver overlay --attachable monitoring 2>/dev/null || echo 'Network monitoring already exists'
"

echo -e "${BLUE}6️⃣ Setting up storage directories${NC}"

# Create directories on NAS
ssh "$NAS_USER@$NAS_HOST" "
    mkdir -p /volume1/sedd-data/{datasets,checkpoints,models,logs,ray-logs,redis}
    mkdir -p /volume1/monitoring/{prometheus,grafana}
    chmod -R 755 /volume1/sedd-data /volume1/monitoring
"

echo ""
echo -e "${GREEN}✅ Docker Swarm Setup Complete!${NC}"
echo ""
echo -e "${BLUE}📊 Cluster Status:${NC}"
ssh "$NAS_USER@$NAS_HOST" "docker node ls"

echo ""
echo -e "${BLUE}🌐 Networks:${NC}"
ssh "$NAS_USER@$NAS_HOST" "docker network ls --filter driver=overlay"

echo ""
echo -e "${BLUE}📂 Storage:${NC}"
echo "Data directory: /volume1/sedd-data"
echo "Monitoring: /volume1/monitoring"

echo ""
echo -e "${BLUE}📋 Next Steps:${NC}"
echo "1. Deploy the training stack:"
echo "   ./deploy_swarm_stack.sh"
echo ""
echo "2. Check services:"
echo "   ssh $NAS_USER@$NAS_HOST docker service ls"
echo ""
echo "3. View logs:"
echo "   ssh $NAS_USER@$NAS_HOST docker service logs <service-name>"
echo ""
echo -e "${BLUE}🔧 Troubleshooting:${NC}"
echo "If deployment fails, check:"
echo "• ssh $NAS_USER@$NAS_HOST docker node ls"
echo "• ssh $NAS_USER@$NAS_HOST docker network ls"
echo "• Firewall settings (ports 2377, 7946, 4789)"
