#!/bin/bash
# Install simple PostgreSQL for Grafana (no operator, no replicas)

set -e

echo "🐘 Installing Simple PostgreSQL for Grafana"
echo "=========================================="

# Step 1: Create namespace if needed
kubectl create namespace monitoring --dry-run=client -o yaml | kubectl apply -f -

# Step 2: Apply PostgreSQL and Grafana configuration
echo "🗄️ Creating PostgreSQL database..."
kubectl apply -f k8s/postgres-simple-setup.yaml

# Step 3: Wait for PostgreSQL to be ready
echo "⏳ Waiting for PostgreSQL to start..."
kubectl wait --for=condition=ready pod -l app=postgres -n monitoring --timeout=120s

# Give PostgreSQL time to initialize databases
sleep 10

# Step 4: Scale down old Grafana instances
echo "🛑 Stopping old Grafana instances with SQLite..."
kubectl scale deployment grafana -n monitoring --replicas=0 2>/dev/null || true
kubectl scale deployment grafana -n metrics-dashboard --replicas=0 2>/dev/null || true

# Step 5: Wait for new Grafana
echo "🚀 Waiting for new Grafana with PostgreSQL..."
kubectl wait --for=condition=ready pod -l app=grafana-postgres -n monitoring --timeout=120s

# Step 6: Show status
echo ""
echo "✅ PostgreSQL-backed Grafana is ready!"
echo ""
echo "📊 Grafana Access:"
echo "  URL: http://<gpu-host>:30302"
echo "  Username: admin"
echo "  Password: cJfKhb4jXC3eVqA"
echo ""
echo "🗄️ Database:"
echo "  Type: PostgreSQL (single instance)"
echo "  No replicas (simpler for development)"
echo "  Database: grafana"
echo ""
echo "✨ Benefits over SQLite:"
echo "  - No database lock issues"
echo "  - Better performance"
echo "  - Handles concurrent connections"
echo ""
echo "🔍 Check status:"
kubectl get pods -n monitoring | grep -E "postgres|grafana"
