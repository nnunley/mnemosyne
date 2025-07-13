#!/bin/bash
# Simplified deployment using Docker volumes - no large file copies needed!

set -e

# Load configuration
source .env 2>/dev/null || {
    echo "❌ Please create .env file first"
    exit 1
}

WORKER_HOST=${WORKER_HOSTNAMES:-<gpu-host>}
NAS_HOST=${NAS_HOSTNAME:-as6604t-b9cb}
SSH_USER=${SSH_USER:-ndn}
SSH_NAS_USER=${SSH_NAS_USER:-norman}

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

log() { echo -e "${BLUE}[$(date '+%H:%M:%S')]${NC} $1"; }
success() { echo -e "${GREEN}✅${NC} $1"; }
error() { echo -e "${RED}❌${NC} $1"; }
warning() { echo -e "${YELLOW}⚠️${NC} $1"; }

# Deploy services using Docker Compose with volumes
deploy_services() {
    local host=$1
    local user=$2
    local compose_file=$3
    local description=$4

    log "Deploying $description on $host..."

    # Copy only the necessary Docker files (small)
    ssh "$user@$host" "mkdir -p ~/sedd-deploy/docker"
    scp docker/docker-compose.volumes.yml "$user@$host":~/sedd-deploy/docker/
    scp Dockerfile "$user@$host":~/sedd-deploy/ 2>/dev/null || true
    scp .env "$user@$host":~/sedd-deploy/

    # Deploy using docker-compose
    ssh "$user@$host" "cd ~/sedd-deploy && docker-compose -f $compose_file up -d"

    if [ $? -eq 0 ]; then
        success "$description deployed on $host"
    else
        error "$description deployment failed on $host"
        return 1
    fi
}

# Main deployment
main() {
    log "🚀 Deploying SEDD Training with Docker Volumes"
    echo "This approach uses Docker volumes - no large file copies needed!"
    echo ""

    # Test connectivity
    log "Testing connectivity..."
    ssh -o ConnectTimeout=5 "$SSH_USER@$WORKER_HOST" "echo 'Worker OK'" || {
        error "Cannot reach worker"
        exit 1
    }
    ssh -o ConnectTimeout=5 "$SSH_NAS_USER@$NAS_HOST" "echo 'NAS OK'" || {
        error "Cannot reach NAS"
        exit 1
    }
    success "Connectivity OK"

    # Deploy storage services to NAS
    log "📦 Deploying storage services to NAS..."
    deploy_services "$NAS_HOST" "$SSH_NAS_USER" \
        "docker/docker-compose.volumes.yml" \
        "MinIO + Redis storage"

    # Wait for storage to initialize
    log "⏳ Waiting for storage services..."
    sleep 10

    # Initialize MinIO buckets
    log "🪣 Setting up MinIO buckets..."
    ssh "$SSH_NAS_USER@$NAS_HOST" "
        docker exec sedd-minio mc alias set local http://localhost:9000 sedd-admin sedd-training-2024 &&
        docker exec sedd-minio mc mb --ignore-existing local/sedd-datasets &&
        docker exec sedd-minio mc mb --ignore-existing local/sedd-checkpoints &&
        docker exec sedd-minio mc mb --ignore-existing local/sedd-logs &&
        docker exec sedd-minio mc mb --ignore-existing local/sedd-models
    " || warning "Bucket setup failed - they may already exist"

    # Deploy Ray worker to workstation
    log "⚙️ Deploying Ray worker to workstation..."
    deploy_services "$WORKER_HOST" "$SSH_USER" \
        "docker/docker-compose.volumes.yml" \
        "Ray worker with GPUs"

    # Deploy Ray head locally (optional)
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        log "🎯 Deploying Ray head locally..."
        docker-compose -f docker/docker-compose.volumes.yml up -d ray-head
        success "Local Ray head deployed"
    else
        warning "Docker not available locally - deploy Ray head on a remote host"
    fi

    success "🎉 Deployment complete!"
    echo ""
    echo "📊 Services deployed:"
    echo "• Storage (${NAS_HOST}): MinIO S3 + Redis"
    echo "• Worker (${WORKER_HOST}): Ray worker with GPUs"
    echo "• Head: Ray coordination node"
    echo ""
    echo "🔗 Access URLs:"
    echo "• MinIO Console: http://${NAS_HOST}:9001"
    echo "• Ray Dashboard: http://localhost:8265"
    echo ""
    echo "🏋️ To start training:"
    echo "docker-compose -f docker/docker-compose.volumes.yml --profile training up trainer"
}

# Command dispatcher
case "${1:-deploy}" in
    "deploy")
        main
        ;;
    "status")
        log "📊 Checking service status..."
        ssh "$SSH_NAS_USER@$NAS_HOST" "cd ~/sedd-deploy && docker-compose -f docker/docker-compose.volumes.yml ps"
        ssh "$SSH_USER@$WORKER_HOST" "cd ~/sedd-deploy && docker-compose -f docker/docker-compose.volumes.yml ps"
        ;;
    "stop")
        log "🛑 Stopping services..."
        ssh "$SSH_NAS_USER@$NAS_HOST" "cd ~/sedd-deploy && docker-compose -f docker/docker-compose.volumes.yml down"
        ssh "$SSH_USER@$WORKER_HOST" "cd ~/sedd-deploy && docker-compose -f docker/docker-compose.volumes.yml down"
        ;;
    "logs")
        service=${2:-minio}
        host=${3:-nas}
        if [ "$host" = "nas" ]; then
            ssh "$SSH_NAS_USER@$NAS_HOST" "cd ~/sedd-deploy && docker-compose -f docker/docker-compose.volumes.yml logs -f $service"
        else
            ssh "$SSH_USER@$WORKER_HOST" "cd ~/sedd-deploy && docker-compose -f docker/docker-compose.volumes.yml logs -f $service"
        fi
        ;;
    *)
        echo "Usage: $0 {deploy|status|stop|logs [service] [host]}"
        echo ""
        echo "Examples:"
        echo "  $0 deploy              # Deploy all services"
        echo "  $0 status              # Check status"
        echo "  $0 logs minio nas      # View MinIO logs on NAS"
        echo "  $0 logs ray-worker worker  # View Ray worker logs"
        ;;
esac
