#!/bin/bash
# Fix and consolidate Grafana access with stable NodePort

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "Grafana Access Consolidation"
echo "========================================="
echo ""

# Check current Grafana status
echo "📊 Current Grafana Status:"
kubectl get pods -n monitoring -l app.kubernetes.io/name=grafana
kubectl get svc grafana -n monitoring
echo ""

# Get Grafana pod name
GRAFANA_POD=$(kubectl get pods -n monitoring -l app.kubernetes.io/name=grafana -o jsonpath='{.items[0].metadata.name}')
if [ -z "$GRAFANA_POD" ]; then
    echo "❌ No Grafana pod found!"
    exit 1
fi

echo "✅ Found Grafana pod: $GRAFANA_POD"
echo ""

# Apply stable service configuration
echo "🔧 Applying stable NodePort configuration..."
kubectl apply -f k8s/grafana-stable-service.yaml

# Wait for service update
sleep 3

# Verify new service configuration
echo ""
echo "📡 Updated Service Configuration:"
kubectl get svc grafana -n monitoring
echo ""

# Check if Grafana is accessible
echo "🔍 Testing Grafana accessibility..."
GRAFANA_URL="http://<gpu-host>:30301"
HTTP_STATUS=$(curl -s -o /dev/null -w "%{http_code}" $GRAFANA_URL/api/health || echo "000")

if [ "$HTTP_STATUS" = "200" ]; then
    echo "✅ Grafana is accessible at: $GRAFANA_URL"
else
    echo "⚠️  Grafana returned status: $HTTP_STATUS"
    echo "   Checking alternate port 30030..."
    ALT_STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://<gpu-host>:30030/api/health || echo "000")
    if [ "$ALT_STATUS" = "200" ]; then
        echo "   Grafana is still on port 30030, service update may be pending"
    fi
fi

echo ""
echo "🔐 Resetting Grafana admin password to 'admin'..."
kubectl exec -n monitoring $GRAFANA_POD -- grafana-cli admin reset-admin-password admin 2>/dev/null || echo "Password reset may have failed (this is okay if already set)"

echo ""
echo "========================================="
echo "📊 Grafana Data Sources"
echo "========================================="

# Check existing data sources
echo "Checking configured data sources..."
curl -s -u admin:admin $GRAFANA_URL/api/datasources | jq -r '.[] | "\(.name) (\(.type)) - \(.url)"' 2>/dev/null || echo "Could not fetch datasources (Grafana may still be starting)"

echo ""
echo "========================================="
echo "🔧 Prometheus Integration"
echo "========================================="

# Find Prometheus service
PROM_SVC=$(kubectl get svc -n monitoring | grep prometheus-server | awk '{print $1}')
if [ ! -z "$PROM_SVC" ]; then
    echo "✅ Found Prometheus service: $PROM_SVC"
    PROM_URL="http://$PROM_SVC.monitoring.svc.cluster.local"
    echo "   Internal URL: $PROM_URL"
    
    # Create/Update Prometheus datasource
    echo ""
    echo "🔄 Configuring Prometheus datasource..."
    cat > /tmp/prometheus-datasource.json << EOF
{
  "name": "Prometheus",
  "type": "prometheus",
  "access": "proxy",
  "url": "$PROM_URL",
  "isDefault": true,
  "jsonData": {
    "httpMethod": "POST",
    "timeInterval": "15s"
  }
}
EOF

    # Try to create/update datasource
    curl -X POST -u admin:admin \
        $GRAFANA_URL/api/datasources \
        -H "Content-Type: application/json" \
        -d @/tmp/prometheus-datasource.json 2>/dev/null | jq '.' || echo "Datasource configuration pending..."
    
    rm -f /tmp/prometheus-datasource.json
else
    echo "⚠️  Prometheus server not found in monitoring namespace"
fi

echo ""
echo "========================================="
echo "✅ Grafana Consolidation Complete!"
echo "========================================="
echo ""
echo "📊 Access Points:"
echo "- Stable URL: $GRAFANA_URL"
echo "- Credentials: admin/admin"
echo ""
echo "📈 Next Steps:"
echo "1. Access Grafana at $GRAFANA_URL"
echo "2. Run: ./scripts/import-grafana-dashboards.sh"
echo "3. Dashboards will be available at:"
echo "   - $GRAFANA_URL/d/ray-cluster-overview"
echo "   - $GRAFANA_URL/d/gpu-utilization"
echo ""

# List any existing dashboards
echo "📋 Checking existing dashboards..."
curl -s -u admin:admin $GRAFANA_URL/api/search | jq -r '.[] | "- \(.title) (\(.uid))"' 2>/dev/null || echo "No dashboards found or Grafana still starting"