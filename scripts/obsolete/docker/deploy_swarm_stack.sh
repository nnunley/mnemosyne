#!/bin/bash
# Deploy SEDD training stack to Docker Swarm

set -e

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Configuration
NAS_HOST="as6604t-b9cb"
NAS_USER="norman"
WORKER_HOST="<gpu-host>"
WORKER_USER="ndn"
STACK_NAME="sedd"

echo -e "${BLUE}🚀 Deploying SEDD Training Stack to Docker Swarm${NC}"
echo "=================================================="
echo "Stack name: $STACK_NAME"
echo ""

echo -e "${BLUE}1️⃣ Preparing deployment files${NC}"

# Copy files to manager node (NAS)
scp docker-swarm-stack.yml prometheus.yml "$NAS_USER@$NAS_HOST":~/

echo -e "${GREEN}✅${NC} Files copied to manager node"

echo -e "${BLUE}2️⃣ Creating required directories${NC}"

# Ensure directories exist on NAS
ssh "$NAS_USER@$NAS_HOST" "
    mkdir -p /volume1/sedd-data/{datasets,checkpoints,models,logs,ray-logs,redis}
    mkdir -p /volume1/monitoring/{prometheus,grafana}
    chmod -R 755 /volume1/sedd-data /volume1/monitoring

    # Create prometheus data directory with correct permissions
    sudo chown -R 65534:65534 /volume1/monitoring/prometheus 2>/dev/null || true
    sudo chown -R 472:472 /volume1/monitoring/grafana 2>/dev/null || true
"

echo -e "${GREEN}✅${NC} Directories created"

echo -e "${BLUE}3️⃣ Deploying stack${NC}"

# Deploy the stack
ssh "$NAS_USER@$NAS_HOST" "
    # Remove existing stack if it exists
    docker stack rm $STACK_NAME 2>/dev/null || true

    # Wait for cleanup
    sleep 10

    # Deploy new stack
    docker stack deploy -c docker-swarm-stack.yml $STACK_NAME
"

echo -e "${GREEN}✅${NC} Stack deployed"

echo -e "${BLUE}4️⃣ Waiting for services to start${NC}"

# Wait for services to be ready
for i in {1..30}; do
    RUNNING_SERVICES=$(ssh "$NAS_USER@$NAS_HOST" "docker stack services $STACK_NAME --format '{{.Name}} {{.Replicas}}' | grep -v '0/' | wc -l")
    TOTAL_SERVICES=$(ssh "$NAS_USER@$NAS_HOST" "docker stack services $STACK_NAME --format '{{.Name}}' | wc -l")

    echo "Services running: $RUNNING_SERVICES/$TOTAL_SERVICES"

    if [ "$RUNNING_SERVICES" -eq "$TOTAL_SERVICES" ]; then
        echo -e "${GREEN}✅${NC} All services are running"
        break
    fi

    if [ $i -eq 30 ]; then
        echo -e "${YELLOW}⚠️${NC} Some services may still be starting"
        break
    fi

    sleep 10
done

echo -e "${BLUE}5️⃣ Service status${NC}"

# Show service status
ssh "$NAS_USER@$NAS_HOST" "
    echo 'Services:'
    docker stack services $STACK_NAME

    echo ''
    echo 'Service logs (recent):'
    docker service logs --tail 5 ${STACK_NAME}_ray-head || true
"

echo ""
echo -e "${GREEN}✅ SEDD Training Stack Deployed!${NC}"
echo ""
echo -e "${BLUE}🔗 Access Points:${NC}"
echo "• Ray Dashboard: http://$WORKER_HOST:8265"
echo "• MinIO Console: http://$NAS_HOST:9001 (sedd-admin/sedd-training-2024)"
echo "• Grafana: http://$NAS_HOST:3000 (admin/sedd-training)"
echo "• Prometheus: http://$NAS_HOST:9090"
echo ""
echo -e "${BLUE}📊 Management Commands:${NC}"
echo "# View services:"
echo "ssh $NAS_USER@$NAS_HOST docker stack services $STACK_NAME"
echo ""
echo "# View logs:"
echo "ssh $NAS_USER@$NAS_HOST docker service logs ${STACK_NAME}_ray-head"
echo "ssh $NAS_USER@$NAS_HOST docker service logs ${STACK_NAME}_sedd-trainer"
echo ""
echo "# Scale services:"
echo "ssh $NAS_USER@$NAS_HOST docker service scale ${STACK_NAME}_ray-worker=2"
echo ""
echo "# Update stack:"
echo "./deploy_swarm_stack.sh"
echo ""
echo "# Remove stack:"
echo "ssh $NAS_USER@$NAS_HOST docker stack rm $STACK_NAME"
echo ""
echo -e "${BLUE}🧪 Test Training:${NC}"
echo "The stack includes a test training job that will run automatically."
echo "Check logs with:"
echo "ssh $NAS_USER@$NAS_HOST docker service logs ${STACK_NAME}_sedd-trainer"
