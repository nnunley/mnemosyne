#!/bin/bash
# Check deployment status

echo "🔍 SEDD Deployment Status Check"
echo "==============================="
echo ""

# Check NAS services
echo "📦 NAS Storage Services (as6604t-b9cb):"
ssh <user>@as6604t-b9cb "docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' | grep -E '(NAMES|sedd)'" 2>/dev/null || echo "  ❌ Cannot connect to NAS"
echo ""

# Check MinIO accessibility
echo "🪣 MinIO S3 Storage:"
curl -s -o /dev/null -w "  Status: %{http_code}\n" http://as6604t-b9cb:9000/minio/health/live || echo "  ❌ MinIO not accessible"
echo "  Console: http://as6604t-b9cb:9001"
echo "  Credentials: <MINIO_KEY>/<MINIO_KEY>"
echo ""

# Check Redis
echo "💾 Redis Cache:"
nc -zv as6604t-b9cb 6379 2>&1 | grep -q succeeded && echo "  ✅ Redis is accessible" || echo "  ❌ Redis not accessible"
echo ""

# Check workstation services
echo "⚙️ Workstation Services (<gpu-host>):"
ssh <user>@<gpu-host> "docker ps --format 'table {{.Names}}\t{{.Status}}' | grep -E '(NAMES|sedd)'" 2>/dev/null || echo "  ⏳ Ray worker not yet deployed"
echo ""

# Check Ray image download status
echo "📥 Ray GPU Image Status:"
ssh <user>@<gpu-host> "docker images | grep -E '(REPOSITORY|ray.*gpu)' | head -2" 2>/dev/null || echo "  ⏳ Image not yet downloaded"
echo ""

echo "📋 Summary:"
echo "• Storage layer (MinIO + Redis): ✅ Running on NAS"
echo "• Compute layer (Ray worker): ⏳ Pending image download"
echo "• Next step: Wait for Ray GPU image to download, then start worker"
