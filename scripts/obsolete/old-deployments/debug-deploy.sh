#!/bin/bash
# Debug deployment issues step by step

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

log() { echo -e "${BLUE}[DEBUG]${NC} $1"; }
success() { echo -e "${GREEN}✅${NC} $1"; }
error() { echo -e "${RED}❌${NC} $1"; }
warning() { echo -e "${YELLOW}⚠️${NC} $1"; }

echo "🔍 Debugging Deployment Issues"
echo "================================"

# Step 1: Test basic connectivity
log "Step 1: Testing basic connectivity..."
if ssh -o ConnectTimeout=5 "$SSH_USER@$WORKER_HOST" "echo 'Worker OK'"; then
    success "Worker connectivity OK"
else
    error "Worker connectivity failed"
    exit 1
fi

if ssh -o ConnectTimeout=5 "$SSH_NAS_USER@$NAS_HOST" "echo 'NAS OK'"; then
    success "NAS connectivity OK"
else
    error "NAS connectivity failed"
    exit 1
fi

# Step 2: Test Docker access
log "Step 2: Testing Docker access..."
echo "Worker Docker:"
if ssh "$SSH_USER@$WORKER_HOST" "docker --version && docker ps"; then
    success "Worker Docker OK"
else
    error "Worker Docker failed"
fi

echo ""
echo "NAS Docker:"
if ssh "$SSH_NAS_USER@$NAS_HOST" "docker --version && docker ps"; then
    success "NAS Docker OK"
else
    error "NAS Docker failed - need to fix permissions"
    warning "Run: ssh $SSH_NAS_USER@$NAS_HOST"
    warning "Then: sudo usermod -aG docker $SSH_NAS_USER"
    warning "Then: sudo chmod 666 /var/run/docker.sock"
fi

# Step 3: Test directory access
log "Step 3: Testing directory access..."
echo "Worker home directory:"
ssh "$SSH_USER@$WORKER_HOST" "ls -la ~/ | head -5"

echo ""
echo "NAS volume1 directory:"
if ssh "$SSH_NAS_USER@$NAS_HOST" "ls -la /volume1/ | head -5"; then
    success "NAS directory access OK"
else
    error "NAS directory access failed"
fi

# Step 4: Test file copy
log "Step 4: Testing file copy..."
echo "Testing small file copy to worker..."
echo "test" > /tmp/test-deploy.txt
if scp /tmp/test-deploy.txt "$SSH_USER@$WORKER_HOST":~/test-deploy.txt; then
    success "Worker file copy OK"
    ssh "$SSH_USER@$WORKER_HOST" "rm ~/test-deploy.txt"
else
    error "Worker file copy failed"
fi

echo ""
echo "Testing small file copy to NAS..."
if scp /tmp/test-deploy.txt "$SSH_NAS_USER@$NAS_HOST":/volume1/test-deploy.txt; then
    success "NAS file copy OK"
    ssh "$SSH_NAS_USER@$NAS_HOST" "rm /volume1/test-deploy.txt"
else
    error "NAS file copy failed"
fi
rm /tmp/test-deploy.txt

# Step 5: Test Docker Compose files
log "Step 5: Checking Docker Compose files..."
if [ -f "docker/docker-compose.storage.yml" ]; then
    success "Storage compose file exists"
else
    error "Storage compose file missing"
fi

if [ -f "docker/docker-compose.workstation.yml" ]; then
    success "Workstation compose file exists"
else
    error "Workstation compose file missing"
fi

# Step 6: Manual minimal deployment test
log "Step 6: Testing minimal deployment..."
echo "Copying minimal files to test..."

# Create a minimal test directory
mkdir -p /tmp/sedd-test
cp .env /tmp/sedd-test/
cp docker/docker-compose.storage.yml /tmp/sedd-test/ 2>/dev/null || warning "Storage compose missing"
cp docker/docker-compose.workstation.yml /tmp/sedd-test/ 2>/dev/null || warning "Workstation compose missing"

echo "Files to copy:"
ls -la /tmp/sedd-test/

# Test minimal copy
if scp -r /tmp/sedd-test "$SSH_USER@$WORKER_HOST":~/; then
    success "Minimal copy to worker OK"
else
    error "Minimal copy to worker failed"
fi

if scp -r /tmp/sedd-test "$SSH_NAS_USER@$NAS_HOST":/volume1/; then
    success "Minimal copy to NAS OK"
else
    error "Minimal copy to NAS failed"
fi

# Cleanup
rm -rf /tmp/sedd-test

echo ""
echo "🎯 Debug Summary:"
echo "================"
echo "Run this script to identify specific issues:"
echo "./debug-deploy.sh"
echo ""
echo "If all tests pass, try deployment again:"
echo "./deploy-remote.sh deploy"
echo ""
echo "For manual deployment:"
echo "1. Fix any failed tests above"
echo "2. Copy project manually: rsync -av . user@host:~/sedd-training/"
echo "3. Run docker commands manually on each host"
