#!/bin/bash
# Deploy comprehensive MLOps training dashboard to Grafana

set -euo pipefail

GRAFANA_URL="http://<gpu-host>:30301"
GRAFANA_USER="admin"
GRAFANA_PASSWORD="admin"
DASHBOARD_FILE="monitoring/mlops-training-dashboard.json"

echo "🚀 Deploying MLOps Training Dashboard to Grafana..."

# Check if dashboard file exists
if [ ! -f "$DASHBOARD_FILE" ]; then
    echo "❌ Dashboard file not found: $DASHBOARD_FILE"
    exit 1
fi

# Check Grafana connectivity
echo "📡 Checking Grafana connectivity..."
if ! curl -s -o /dev/null -w "%{http_code}" "$GRAFANA_URL/api/health" | grep -q "200"; then
    echo "❌ Cannot connect to Grafana at $GRAFANA_URL"
    echo "   Make sure Grafana is running and accessible"
    exit 1
fi

# Create or verify Prometheus datasource
echo "🔗 Configuring Prometheus datasource..."
DATASOURCE_CONFIG='{
  "name": "Prometheus",
  "type": "prometheus",
  "url": "http://prometheus.monitoring.svc.cluster.local:9090",
  "access": "proxy",
  "isDefault": true,
  "jsonData": {
    "timeInterval": "10s",
    "queryTimeout": "60s",
    "httpMethod": "POST"
  }
}'

# Check if datasource exists
DATASOURCE_EXISTS=$(curl -s -u "$GRAFANA_USER:$GRAFANA_PASSWORD" \
    "$GRAFANA_URL/api/datasources/name/Prometheus" \
    -w "%{http_code}" -o /dev/null || echo "404")

if [ "$DATASOURCE_EXISTS" = "404" ]; then
    echo "📊 Creating Prometheus datasource..."
    curl -X POST -u "$GRAFANA_USER:$GRAFANA_PASSWORD" \
        -H "Content-Type: application/json" \
        -d "$DATASOURCE_CONFIG" \
        "$GRAFANA_URL/api/datasources" \
        -o /dev/null -s
else
    echo "✅ Prometheus datasource already exists"
fi

# Import the MLOps dashboard
echo "📈 Importing MLOps Training Dashboard..."
IMPORT_RESPONSE=$(curl -X POST -u "$GRAFANA_USER:$GRAFANA_PASSWORD" \
    -H "Content-Type: application/json" \
    -d @"$DASHBOARD_FILE" \
    "$GRAFANA_URL/api/dashboards/db" \
    -s)

if echo "$IMPORT_RESPONSE" | grep -q "success"; then
    echo "✅ Dashboard imported successfully!"
    DASHBOARD_UID=$(echo "$IMPORT_RESPONSE" | grep -o '"uid":"[^"]*' | cut -d'"' -f4)
    echo "📊 Dashboard URL: $GRAFANA_URL/d/$DASHBOARD_UID/mlops-training-dashboard"
else
    echo "❌ Failed to import dashboard:"
    echo "$IMPORT_RESPONSE"
    exit 1
fi

# Configure MLflow metrics export (if needed)
echo ""
echo "📝 To enable MLflow metrics in Prometheus:"
echo "   1. Add prometheus_client to your training requirements"
echo "   2. Use the MLflow Prometheus exporter:"
echo "      from mlflow.tracking import MlflowClient"
echo "      from prometheus_client import Gauge, start_http_server"
echo ""
echo "   3. Or use the mlflow-prometheus-bridge.py script"

# Create additional dashboards for specific needs
echo ""
echo "🎯 Additional dashboards available:"
echo "   - Ray Cluster Overview: k8s/grafana-ray-dashboards.json"
echo "   - SEDD Training Progress: monitoring/sedd-training-dashboard-fixed.json"
echo "   - System Metrics: monitoring/system-metrics-dashboard-fixed.json"

echo ""
echo "🎉 MLOps dashboard deployment complete!"
echo "   Access at: $GRAFANA_URL/d/mlops-training/mlops-training-dashboard"
echo ""
echo "📊 Key metrics being tracked:"
echo "   ✓ Training progress (epochs, steps, perplexity)"
echo "   ✓ Loss metrics (train, validation, components)"
echo "   ✓ GPU utilization and memory"
echo "   ✓ Training throughput (tokens/sec)"
echo "   ✓ Model quality (MAUVE, BLEU scores)"
echo "   ✓ Gradient statistics"
echo "   ✓ Memory bank utilization"
echo "   ✓ Ray cluster health"
echo "   ✓ System resources"
