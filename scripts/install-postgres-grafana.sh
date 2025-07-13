#!/bin/bash
# Install PostgreSQL operator and migrate Grafana to use it

set -e

echo "🐘 Installing PostgreSQL Operator for Grafana"
echo "=========================================="

# Step 1: Install CloudNativePG operator
echo "📦 Installing CloudNativePG operator..."
kubectl apply -f https://raw.githubusercontent.com/cloudnative-pg/cloudnative-pg/release-1.22/releases/cnpg-1.22.0.yaml

echo "⏳ Waiting for operator to be ready..."
kubectl wait --for=condition=ready pod -l app.kubernetes.io/name=cloudnative-pg -n cnpg-system --timeout=300s

# Step 2: Create PostgreSQL clusters
echo "🗄️ Creating PostgreSQL clusters..."
kubectl apply -f k8s/postgres-operator-setup.yaml

# Step 3: Wait for PostgreSQL to be ready
echo "⏳ Waiting for PostgreSQL clusters to be ready..."
sleep 30

# Check Grafana PostgreSQL
kubectl wait --for=condition=ready pod -l postgresql.cnpg.io/cluster=grafana-postgres -n monitoring --timeout=300s || {
    echo "⚠️ Grafana PostgreSQL not ready yet, checking status..."
    kubectl get pods -n monitoring -l postgresql.cnpg.io/cluster=grafana-postgres
}

# Step 4: Stop old Grafana to release SQLite lock
echo "🛑 Stopping old Grafana instances..."
kubectl scale deployment grafana -n monitoring --replicas=0
kubectl scale deployment grafana -n metrics-dashboard --replicas=0

# Step 5: Wait for new Grafana with PostgreSQL
echo "🚀 Starting new Grafana with PostgreSQL..."
sleep 10

# Check if deployment exists, if not the YAML will create it
kubectl get deployment grafana-postgres -n monitoring || echo "New deployment will be created"

# Step 6: Show access information
echo ""
echo "✅ PostgreSQL-backed Grafana is being deployed!"
echo ""
echo "📊 New Grafana Access:"
echo "  URL: http://<gpu-host>:30302"
echo "  Username: admin"
echo "  Password: cJfKhb4jXC3eVqA"
echo ""
echo "🗄️ Database Details:"
echo "  Type: PostgreSQL"
echo "  Replicas: 2 (Primary + Standby)"
echo "  Automatic failover: Yes"
echo ""
echo "📌 Benefits:"
echo "  - No more database lock issues"
echo "  - Better performance"
echo "  - High availability"
echo "  - Concurrent access"
echo ""
echo "🔍 Check status with:"
echo "  kubectl get pods -n monitoring -l app=grafana-postgres"
echo "  kubectl get postgresql -n monitoring"
echo ""
echo "📝 To migrate dashboards from old instance:"
echo "  1. Export dashboards from old Grafana"
echo "  2. Import to new instance at port 30302"
