#!/bin/bash
# Setup script for NAS Git hosting service

set -euo pipefail

# Configuration
NAS_HOST="as6604t-b9cb.local"
NAS_USER="norman"
GITEA_PORT="3000"
NGINX_PORT="8081"
SSH_PORT="2223"

echo "🚀 Setting up Local Git Hosting Service on NAS"
echo "================================================="

# Function to run commands on NAS
run_on_nas() {
    ssh "${NAS_USER}@${NAS_HOST}" "$@"
}

# Function to copy files to NAS
copy_to_nas() {
    scp "$1" "${NAS_USER}@${NAS_HOST}:$2"
}

echo "📋 Step 1: Preparing NAS environment..."

# Create directories on NAS
run_on_nas "mkdir -p /volume1/docker/gitea/config"
run_on_nas "mkdir -p /volume1/docker/gitea/data"
run_on_nas "mkdir -p /volume1/docker/gitea-runner"
run_on_nas "mkdir -p /volume1/git-hosting"

echo "📄 Step 2: Copying configuration files..."

# Copy docker-compose and nginx config
copy_to_nas "docker-compose.gitea.yml" "/volume1/git-hosting/docker-compose.yml"
copy_to_nas "nginx.conf" "/volume1/git-hosting/nginx.conf"

echo "🐳 Step 3: Starting Git hosting services..."

# Start the services
run_on_nas "cd /volume1/git-hosting && docker compose down --remove-orphans || true"
run_on_nas "cd /volume1/git-hosting && docker compose pull"
run_on_nas "cd /volume1/git-hosting && docker compose up -d"

echo "⏳ Step 4: Waiting for services to start..."
sleep 30

echo "🔍 Step 5: Checking service health..."

# Check if services are running
if run_on_nas "curl -f http://localhost:${GITEA_PORT}/api/healthz" >/dev/null 2>&1; then
    echo "✅ Gitea is running on port ${GITEA_PORT}"
else
    echo "❌ Gitea health check failed"
    run_on_nas "cd /volume1/git-hosting && docker compose logs gitea"
fi

if run_on_nas "curl -f http://localhost:${NGINX_PORT}/health" >/dev/null 2>&1; then
    echo "✅ Nginx proxy is running on port ${NGINX_PORT}"
else
    echo "❌ Nginx health check failed"
    run_on_nas "cd /volume1/git-hosting && docker compose logs gitea-nginx"
fi

echo "🔧 Step 6: Initial Gitea configuration..."

# Wait a bit more for Gitea to fully initialize
sleep 10

# Create initial admin user (you can change these)
ADMIN_USER="admin"
ADMIN_EMAIL="admin@${NAS_HOST}"
ADMIN_PASS="ChangeMe123!"

echo "👤 Creating admin user: ${ADMIN_USER}"
run_on_nas "cd /volume1/git-hosting && docker compose exec -T gitea gitea admin user create --username '${ADMIN_USER}' --email '${ADMIN_EMAIL}' --password '${ADMIN_PASS}' --admin" || {
    echo "⚠️  Admin user might already exist or Gitea not ready yet"
}

echo "📊 Step 7: Service status summary..."

run_on_nas "cd /volume1/git-hosting && docker compose ps"

echo ""
echo "🎉 Git Hosting Setup Complete!"
echo "==============================="
echo ""
echo "🌐 Access URLs:"
echo "  Gitea Web UI:     http://${NAS_HOST}:${GITEA_PORT}"
echo "  Nginx Proxy:      http://${NAS_HOST}:${NGINX_PORT}"
echo "  SSH Git Access:   ssh://git@${NAS_HOST}:${SSH_PORT}"
echo ""
echo "👤 Admin Credentials:"
echo "  Username: ${ADMIN_USER}"
echo "  Password: ${ADMIN_PASS}"
echo "  Email:    ${ADMIN_EMAIL}"
echo ""
echo "📝 Next Steps:"
echo "  1. Visit http://${NAS_HOST}:${GITEA_PORT} and log in"
echo "  2. Create organizations for datasets (exercism, learnxy)"
echo "  3. Run the dataset mirroring script"
echo ""
echo "🔧 Management Commands:"
echo "  Start:   ssh ${NAS_USER}@${NAS_HOST} 'cd /volume1/git-hosting && docker compose up -d'"
echo "  Stop:    ssh ${NAS_USER}@${NAS_HOST} 'cd /volume1/git-hosting && docker compose down'"
echo "  Logs:    ssh ${NAS_USER}@${NAS_HOST} 'cd /volume1/git-hosting && docker compose logs -f'"
echo "  Status:  ssh ${NAS_USER}@${NAS_HOST} 'cd /volume1/git-hosting && docker compose ps'"
