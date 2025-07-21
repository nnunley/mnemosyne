#!/bin/bash
# Import Grafana dashboards - working version

echo "========================================="
echo "Grafana Dashboard Import"
echo "========================================="
echo ""

# Configuration
GRAFANA_URL="http://<gpu-host>:30301"
GRAFANA_USER="admin"
GRAFANA_PASS="admin_secret"

# Test authentication first
echo "🔍 Testing Grafana authentication..."
AUTH_TEST=$(curl -s -o /dev/null -w "%{http_code}" -u $GRAFANA_USER:$GRAFANA_PASS $GRAFANA_URL/api/health)
if [ "$AUTH_TEST" != "200" ]; then
    echo "❌ Authentication failed! HTTP status: $AUTH_TEST"
    echo "   Trying to reset password..."
    export KUBECONFIG=~/.kube/k3s-workstation-config
    kubectl exec -n monitoring $(kubectl get pods -n monitoring -l app=grafana -o jsonpath='{.items[0].metadata.name}') -- grafana cli admin reset-admin-password admin
    sleep 2
fi

# Create/update Prometheus datasource
echo ""
echo "📊 Configuring Prometheus datasource..."
DATASOURCE_JSON='{
  "name": "Prometheus",
  "type": "prometheus",
  "url": "http://prometheus.monitoring.svc.cluster.local:9090",
  "access": "proxy",
  "isDefault": true,
  "jsonData": {
    "httpMethod": "POST",
    "timeInterval": "15s"
  }
}'

# Delete existing datasource if present
curl -s -X DELETE -u $GRAFANA_USER:$GRAFANA_PASS "$GRAFANA_URL/api/datasources/name/Prometheus" >/dev/null 2>&1

# Create new datasource
DS_RESPONSE=$(curl -s -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/datasources" \
    -H "Content-Type: application/json" \
    -d "$DATASOURCE_JSON")

echo "Datasource response: $DS_RESPONSE"

# Get datasource UID
DATASOURCE_UID=$(curl -s -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/datasources/name/Prometheus" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'prometheus'))")

echo "✅ Datasource UID: $DATASOURCE_UID"

# Import Ray Cluster Overview dashboard
echo ""
echo "📤 Importing Ray Cluster Overview dashboard..."

# Update dashboard with correct datasource UID
cat k8s/grafana-ray-dashboards.json | sed "s/\${datasource}/$DATASOURCE_UID/g" > /tmp/ray-dashboard-import.json

# Import dashboard
IMPORT_RESPONSE=$(curl -s -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/dashboards/db" \
    -H "Content-Type: application/json" \
    -d @/tmp/ray-dashboard-import.json)

if echo "$IMPORT_RESPONSE" | grep -q "success"; then
    echo "✅ Ray Cluster Overview dashboard imported!"
    DASHBOARD_UID=$(echo "$IMPORT_RESPONSE" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'ray-cluster-overview'))")
    echo "   URL: $GRAFANA_URL/d/$DASHBOARD_UID"
else
    echo "❌ Failed to import dashboard"
    echo "   Response: $IMPORT_RESPONSE"
fi

# Import GPU Utilization dashboard
echo ""
echo "📤 Creating GPU Utilization dashboard..."

cat > /tmp/gpu-dashboard.json << EOF
{
  "dashboard": {
    "id": null,
    "uid": "gpu-metrics",
    "title": "GPU Metrics",
    "tags": ["gpu", "ray", "monitoring"],
    "timezone": "browser",
    "schemaVersion": 38,
    "version": 1,
    "refresh": "10s",
    "panels": [
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$DATASOURCE_UID"
        },
        "fieldConfig": {
          "defaults": {
            "color": {
              "mode": "palette-classic"
            },
            "custom": {
              "axisLabel": "",
              "axisPlacement": "auto",
              "barAlignment": 0,
              "drawStyle": "line",
              "fillOpacity": 10,
              "gradientMode": "none",
              "hideFrom": {
                "tooltip": false,
                "viz": false,
                "legend": false
              },
              "lineInterpolation": "linear",
              "lineWidth": 1,
              "pointSize": 5,
              "scaleDistribution": {
                "type": "linear"
              },
              "showPoints": "never",
              "spanNulls": false,
              "stacking": {
                "group": "A",
                "mode": "none"
              },
              "thresholdsStyle": {
                "mode": "off"
              }
            },
            "mappings": [],
            "thresholds": {
              "mode": "absolute",
              "steps": [
                {
                  "color": "green",
                  "value": null
                },
                {
                  "color": "red",
                  "value": 80
                }
              ]
            },
            "unit": "percent"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 24,
          "x": 0,
          "y": 0
        },
        "id": 1,
        "options": {
          "legend": {
            "calcs": ["lastNotNull", "mean"],
            "displayMode": "table",
            "placement": "bottom"
          },
          "tooltip": {
            "mode": "multi",
            "sort": "none"
          }
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$DATASOURCE_UID"
            },
            "expr": "ray_node_gpus_utilization * 100",
            "refId": "A",
            "legendFormat": "GPU Utilization %"
          }
        ],
        "title": "GPU Utilization",
        "type": "timeseries"
      }
    ]
  }
}
EOF

GPU_RESPONSE=$(curl -s -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/dashboards/db" \
    -H "Content-Type: application/json" \
    -d @/tmp/gpu-dashboard.json)

if echo "$GPU_RESPONSE" | grep -q "success"; then
    echo "✅ GPU Metrics dashboard imported!"
    GPU_UID=$(echo "$GPU_RESPONSE" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'gpu-metrics'))")
    echo "   URL: $GRAFANA_URL/d/$GPU_UID"
else
    echo "⚠️  GPU dashboard might already exist"
fi

# Cleanup
rm -f /tmp/ray-dashboard-import.json /tmp/gpu-dashboard.json

echo ""
echo "========================================="
echo "✅ Import Complete!"
echo "========================================="
echo ""
echo "📊 Access your dashboards at:"
echo "- Grafana: $GRAFANA_URL (admin/admin)"
echo "- Ray Cluster: $GRAFANA_URL/d/ray-cluster-overview"
echo "- GPU Metrics: $GRAFANA_URL/d/gpu-metrics"
echo ""
echo "🔍 To check if metrics are flowing:"
echo "1. Deploy a Ray cluster: kubectl apply -f k8s/raycluster-scaled.yaml"
echo "2. Wait 2-3 minutes for metrics"
echo "3. Check Prometheus targets: http://<gpu-host>:30090/targets"
echo ""
