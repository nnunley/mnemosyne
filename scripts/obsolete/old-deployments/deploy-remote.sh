#!/bin/bash
# Simple remote deployment script for SEDD training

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

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log() {
    echo -e "${BLUE}[$(date '+%H:%M:%S')]${NC} $1"
}

success() {
    echo -e "${GREEN}✅${NC} $1"
}

error() {
    echo -e "${RED}❌${NC} $1"
}

warning() {
    echo -e "${YELLOW}⚠️${NC} $1"
}

# Function to run command on remote host
run_remote() {
    local host=$1
    local user=$2
    local command=$3
    local description=$4

    log "$description on $host..."

    if ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no "$user@$host" "$command"; then
        success "$description completed on $host"
        return 0
    else
        error "$description failed on $host"
        return 1
    fi
}

# Function to copy files to remote host
copy_to_remote() {
    local host=$1
    local user=$2
    local source=$3
    local dest=$4
    local description=$5

    log "$description to $host..."

    if rsync -av --delete --exclude='.git' --exclude='data' --exclude='*.pyc' \
       -e "ssh -o ConnectTimeout=10 -o StrictHostKeyChecking=no" \
       "$source" "$user@$host:$dest"; then
        success "$description completed"
        return 0
    else
        error "$description failed"
        return 1
    fi
}

# Test connectivity
test_connectivity() {
    log "Testing connectivity to remote hosts..."

    if ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=no "$SSH_USER@$WORKER_HOST" "echo 'Worker reachable'"; then
        success "Worker ($WORKER_HOST) is reachable"
    else
        error "Cannot reach worker ($WORKER_HOST)"
        return 1
    fi

    if ssh -o ConnectTimeout=5 -o StrictHostKeyChecking=no "$SSH_NAS_USER@$NAS_HOST" "echo 'NAS reachable'"; then
        success "NAS ($NAS_HOST) is reachable"
    else
        error "Cannot reach NAS ($NAS_HOST)"
        return 1
    fi
}

# Deploy to all hosts
deploy_all() {
    log "🚀 Starting distributed deployment..."

    # Test connectivity first
    test_connectivity || exit 1

    # 1. Deploy to NAS (Storage layer)
    log "📦 Deploying storage services to NAS..."

    # Create directory on NAS first
    run_remote "$NAS_HOST" "$SSH_NAS_USER" \
        "mkdir -p /volume1/docker/sedd-training" \
        "Creating directory on NAS"

    copy_to_remote "$NAS_HOST" "$SSH_NAS_USER" "." "/volume1/docker/sedd-training/" "Copying project to NAS"

    run_remote "$NAS_HOST" "$SSH_NAS_USER" \
        "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml pull" \
        "Pulling storage images"

    run_remote "$NAS_HOST" "$SSH_NAS_USER" \
        "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml up -d" \
        "Starting storage services"

    # Wait for MinIO to start
    log "⏳ Waiting for MinIO to initialize..."
    sleep 10

    # Setup MinIO buckets
    run_remote "$NAS_HOST" "$SSH_NAS_USER" \
        "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml --profile setup up" \
        "Setting up MinIO buckets"

    # 2. Deploy to Worker (Compute layer)
    log "⚙️ Deploying compute services to worker..."
    copy_to_remote "$WORKER_HOST" "$SSH_USER" "." "~/sedd-training/" "Copying project to worker"

    run_remote "$WORKER_HOST" "$SSH_USER" \
        "cd ~/sedd-training && docker build -t sedd-training:latest ." \
        "Building training image on worker"

    # 3. Start Ray head locally (if Docker available)
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        log "🎯 Starting Ray head node locally..."
        docker-compose up -d ray-head
        success "Ray head node started"

        # Wait for head node
        sleep 5

        # Start worker
        run_remote "$WORKER_HOST" "$SSH_USER" \
            "cd ~/sedd-training && docker-compose -f docker/docker-compose.workstation.yml up -d" \
            "Starting Ray worker with GPUs"

        # Check cluster status
        log "📊 Checking cluster status..."
        sleep 5
        docker exec sedd-ray-head ray status || warning "Cluster status check failed"

    else
        warning "Docker not available locally - you'll need to start Ray head manually"
    fi

    success "🎉 Deployment complete!"
    echo ""
    echo "📋 Services deployed:"
    echo "• NAS ($NAS_HOST): MinIO S3 storage + Redis cache"
    echo "• Worker ($WORKER_HOST): Ray worker + GPU compute"
    echo "• Local: Ray head node (if Docker available)"
    echo ""
    echo "🔗 Access URLs:"
    echo "• MinIO Console: http://$NAS_HOST:9001"
    echo "• Ray Dashboard: http://localhost:8265 (if local head node running)"
    echo ""
    echo "🏋️ Start training:"
    echo "python train_distributed.py --stage 1"
}

# Upload sample data
upload_data() {
    log "📤 Uploading sample datasets..."

    run_remote "$NAS_HOST" "$SSH_NAS_USER" \
        "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml --profile upload up" \
        "Uploading sample datasets"
}

# Stop all services
stop_all() {
    log "🛑 Stopping all services..."

    # Stop local services
    if command -v docker >/dev/null 2>&1; then
        docker-compose down 2>/dev/null || true
    fi

    # Stop worker
    run_remote "$WORKER_HOST" "$SSH_USER" \
        "cd ~/sedd-training && docker-compose -f docker/docker-compose.workstation.yml down" \
        "Stopping worker services" || true

    # Stop storage (optional)
    read -p "Stop storage services on NAS? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        run_remote "$NAS_HOST" "$SSH_NAS_USER" \
            "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml down" \
            "Stopping storage services"
    fi

    success "Services stopped"
}

# Check status
check_status() {
    log "📊 Checking service status..."

    echo ""
    echo "🗄️ NAS Storage:"
    run_remote "$NAS_HOST" "$SSH_NAS_USER" \
        "cd /volume1/docker/sedd-training && docker-compose -f docker/docker-compose.storage.yml ps" \
        "Checking NAS services"

    echo ""
    echo "⚙️ Worker Compute:"
    run_remote "$WORKER_HOST" "$SSH_USER" \
        "cd ~/sedd-training && docker-compose -f docker/docker-compose.workstation.yml ps" \
        "Checking worker services"

    echo ""
    echo "🎯 Ray Cluster:"
    if docker ps | grep -q sedd-ray-head; then
        docker exec sedd-ray-head ray status
    else
        warning "Ray head node not running locally"
    fi
}

# Main command dispatcher
case "${1:-deploy}" in
    "deploy")
        deploy_all
        ;;
    "upload")
        upload_data
        ;;
    "stop")
        stop_all
        ;;
    "status")
        check_status
        ;;
    "test")
        test_connectivity
        ;;
    *)
        echo "Usage: $0 {deploy|upload|stop|status|test}"
        echo ""
        echo "Commands:"
        echo "  deploy  - Deploy services to all hosts"
        echo "  upload  - Upload sample datasets"
        echo "  stop    - Stop all services"
        echo "  status  - Check service status"
        echo "  test    - Test connectivity"
        ;;
esac
