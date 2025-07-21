#!/bin/bash
# Convert existing registry to pull-through cache

echo "🔄 Converting Existing Registry to Pull-Through Cache"
echo "==================================================="
echo ""
echo "⚠️  WARNING: This will reconfigure the registry at port 5100"
echo "   Existing images will remain accessible"
echo ""
read -p "Continue? (y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Cancelled."
    exit 1
fi

# Switch to NAS context
docker context use nas-local

# Create a config file for pull-through cache
echo ""
echo "📝 Creating pull-through cache configuration..."
cat > /tmp/registry-config.yml <<'EOF'
version: 0.1
log:
  fields:
    service: registry
storage:
  cache:
    blobdescriptor: inmemory
  filesystem:
    rootdirectory: /var/lib/registry
  delete:
    enabled: true
http:
  addr: :5000
  headers:
    X-Content-Type-Options: [nosniff]
    Access-Control-Allow-Origin: ["*"]
    Access-Control-Allow-Methods: ["HEAD", "GET", "OPTIONS", "DELETE", "PUT", "POST"]
    Access-Control-Allow-Headers: ["Authorization", "Accept", "Content-Type"]
health:
  storagedriver:
    enabled: true
    interval: 10s
    threshold: 3
proxy:
  remoteurl: https://registry-1.docker.io
  ttl: 168h
EOF

echo "✅ Configuration file created"

# Stop the existing registry
echo ""
echo "🛑 Stopping existing registry..."
docker stop push-registry

# Backup existing data
echo ""
echo "💾 Backing up existing registry data..."
docker run --rm -v push-registry-data:/data -v $(pwd):/backup alpine \
  tar czf /backup/registry-backup-$(date +%Y%m%d-%H%M%S).tar.gz -C /data .

# Remove old container
echo ""
echo "🗑️  Removing old container..."
docker rm push-registry

# Start new pull-through cache registry
echo ""
echo "🚀 Starting pull-through cache registry..."
docker run -d \
  --name push-registry \
  --restart=unless-stopped \
  -p 5100:5000 \
  -v push-registry-data:/var/lib/registry \
  -v /tmp/registry-config.yml:/etc/docker/registry/config.yml:ro \
  -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Origin='["*"]' \
  -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Methods='["HEAD","GET","OPTIONS","DELETE","PUT","POST"]' \
  -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Headers='["Authorization","Accept","Content-Type"]' \
  registry:2

# Wait and check
sleep 5

if docker ps | grep -q push-registry; then
    echo "✅ Registry restarted as pull-through cache!"
else
    echo "❌ Failed to start. Rolling back..."
    docker logs push-registry
    
    # Rollback
    docker rm push-registry
    docker run -d \
      --name push-registry \
      --restart=unless-stopped \
      -p 5100:5000 \
      -v push-registry-data:/var/lib/registry \
      -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Methods='["HEAD", "GET", "OPTIONS", "DELETE", "PUT", "POST"]' \
      -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Headers='["Authorization", "Accept", "Content-Type"]' \
      -e REGISTRY_HTTP_ADDR="0.0.0.0:5000" \
      -e REGISTRY_STORAGE_DELETE_ENABLED="true" \
      -e REGISTRY_HTTP_HEADERS_Access-Control-Allow-Origin='["*"]' \
      registry:2
    echo "✅ Rolled back to original configuration"
    exit 1
fi

# Test the new configuration
echo ""
echo "🧪 Testing pull-through functionality..."
docker pull as6604t-b9cb.local:5100/library/alpine:latest

echo ""
echo "✅ Registry at port 5100 is now a pull-through cache!"
echo ""
echo "📋 K3s Configuration Update:"
echo "Add to /etc/rancher/k3s/registries.yaml:"
echo ""
cat <<EOF
mirrors:
  docker.io:
    endpoint:
      - "http://as6604t-b9cb.local:5100"
EOF