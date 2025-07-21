#!/bin/bash
# Import Grafana dashboards for Ray cluster monitoring

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "Grafana Dashboard Import Script"
echo "========================================="
echo ""

# Grafana configuration - try both ports
GRAFANA_PRIMARY="http://<gpu-host>:30301"
GRAFANA_ALTERNATE="http://<gpu-host>:30030"
GRAFANA_USER="admin"
# Try to get password from secret first
GRAFANA_PASS=$(kubectl get secret grafana-admin -n monitoring -o jsonpath='{.data.admin-password}' 2>/dev/null | base64 -d)
if [ -z "$GRAFANA_PASS" ]; then
    GRAFANA_PASS="admin"  # Fallback to default
fi

# Test which port is active
echo "🔍 Detecting active Grafana port..."
if curl -s -o /dev/null -w "%{http_code}" $GRAFANA_PRIMARY/api/health | grep -q "200"; then
    GRAFANA_URL=$GRAFANA_PRIMARY
    echo "✅ Using port 30301"
elif curl -s -o /dev/null -w "%{http_code}" $GRAFANA_ALTERNATE/api/health | grep -q "200"; then
    GRAFANA_URL=$GRAFANA_ALTERNATE
    echo "✅ Using port 30030"
else
    echo "❌ Grafana not accessible on either port!"
    echo "   Run: ./scripts/fix-grafana-access.sh"
    exit 1
fi

# Check if dashboard JSON exists
if [ ! -f "k8s/grafana-ray-dashboards.json" ]; then
    echo "❌ Dashboard file not found: k8s/grafana-ray-dashboards.json"
    exit 1
fi

echo "📊 Importing Ray Cluster Overview dashboard..."

# First, ensure Prometheus datasource exists
echo "🔄 Checking Prometheus datasource..."
DATASOURCE_CHECK=$(curl -s -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/datasources/name/Prometheus" \
    -H "Content-Type: application/json")

if [[ ! $DATASOURCE_CHECK == *"id"* ]]; then
    echo "⚠️  Prometheus datasource not found, creating it..."
    
    # Create Prometheus datasource
    curl -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
        "$GRAFANA_URL/api/datasources" \
        -H "Content-Type: application/json" \
        -d '{
            "name": "Prometheus",
            "type": "prometheus",
            "url": "http://prometheus-server.monitoring.svc.cluster.local",
            "access": "proxy",
            "isDefault": true,
            "jsonData": {
                "httpMethod": "POST",
                "timeInterval": "15s"
            }
        }'
    echo ""
fi

# Get Prometheus datasource UID
DATASOURCE_UID=$(curl -s -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/datasources/name/Prometheus" \
    -H "Content-Type: application/json" | grep -o '"uid":"[^"]*' | cut -d'"' -f4)

echo "✅ Prometheus datasource UID: $DATASOURCE_UID"

# Update dashboard JSON with correct datasource UID
echo "🔄 Updating dashboard with datasource UID..."
cp k8s/grafana-ray-dashboards.json /tmp/grafana-ray-dashboards-import.json

# Replace ${datasource} with actual UID
if [[ "$OSTYPE" == "darwin"* ]]; then
    # macOS sed syntax
    sed -i '' "s/\${datasource}/$DATASOURCE_UID/g" /tmp/grafana-ray-dashboards-import.json
else
    # Linux sed syntax
    sed -i "s/\${datasource}/$DATASOURCE_UID/g" /tmp/grafana-ray-dashboards-import.json
fi

# Import the dashboard
echo "📤 Importing dashboard..."
IMPORT_RESPONSE=$(curl -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/dashboards/db" \
    -H "Content-Type: application/json" \
    -d @/tmp/grafana-ray-dashboards-import.json)

# Check if import was successful
if [[ $IMPORT_RESPONSE == *"success"* ]]; then
    echo "✅ Dashboard imported successfully!"
    
    # Extract dashboard URL
    DASHBOARD_UID=$(echo $IMPORT_RESPONSE | grep -o '"uid":"[^"]*' | cut -d'"' -f4)
    echo ""
    echo "🎉 Dashboard available at: $GRAFANA_URL/d/$DASHBOARD_UID/ray-cluster-overview"
else
    echo "❌ Failed to import dashboard"
    echo "Response: $IMPORT_RESPONSE"
    exit 1
fi

# Clean up
rm -f /tmp/grafana-ray-dashboards-import.json

echo ""
echo "========================================="
echo "📊 Additional Dashboards"
echo "========================================="

# Create a simple GPU utilization dashboard
cat > /tmp/gpu-utilization-dashboard.json << 'EOF'
{
  "dashboard": {
    "id": null,
    "uid": "gpu-utilization",
    "title": "GPU Utilization",
    "tags": ["gpu", "training", "monitoring"],
    "timezone": "browser",
    "schemaVersion": 38,
    "version": 1,
    "refresh": "5s",
    "time": {
      "from": "now-30m",
      "to": "now"
    },
    "panels": [
      {
        "datasource": {
          "type": "prometheus",
          "uid": "DATASOURCE_UID"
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
              "lineWidth": 2,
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
            "unit": "percent",
            "max": 100,
            "min": 0
          },
          "overrides": []
        },
        "gridPos": {
          "h": 10,
          "w": 24,
          "x": 0,
          "y": 0
        },
        "id": 1,
        "options": {
          "legend": {
            "calcs": ["lastNotNull", "mean", "max"],
            "displayMode": "table",
            "placement": "bottom"
          },
          "tooltip": {
            "mode": "multi",
            "sort": "desc"
          }
        },
        "pluginVersion": "9.5.2",
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "DATASOURCE_UID"
            },
            "expr": "ray_node_gpus_utilization * 100",
            "refId": "A",
            "legendFormat": "GPU {{gpu_id}} - {{node_id}}"
          }
        ],
        "title": "GPU Utilization %",
        "type": "timeseries"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "DATASOURCE_UID"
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
              "lineWidth": 2,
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
                  "value": 20000
                }
              ]
            },
            "unit": "decmbytes"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 10,
          "w": 24,
          "x": 0,
          "y": 10
        },
        "id": 2,
        "options": {
          "legend": {
            "calcs": ["lastNotNull", "mean", "max"],
            "displayMode": "table",
            "placement": "bottom"
          },
          "tooltip": {
            "mode": "multi",
            "sort": "desc"
          }
        },
        "pluginVersion": "9.5.2",
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "DATASOURCE_UID"
            },
            "expr": "ray_node_gpu_memory_used / 1024 / 1024",
            "refId": "A",
            "legendFormat": "GPU {{gpu_id}} Memory - {{node_id}}"
          }
        ],
        "title": "GPU Memory Usage (MB)",
        "type": "timeseries"
      }
    ]
  }
}
EOF

# Replace datasource UID
sed -i.bak "s/DATASOURCE_UID/$DATASOURCE_UID/g" /tmp/gpu-utilization-dashboard.json
rm -f /tmp/gpu-utilization-dashboard.json.bak

echo "📤 Importing GPU Utilization dashboard..."
GPU_RESPONSE=$(curl -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/dashboards/db" \
    -H "Content-Type: application/json" \
    -d @/tmp/gpu-utilization-dashboard.json)

if [[ $GPU_RESPONSE == *"success"* ]]; then
    GPU_UID=$(echo $GPU_RESPONSE | grep -o '"uid":"[^"]*' | cut -d'"' -f4)
    echo "✅ GPU dashboard imported!"
    echo "🎉 Available at: $GRAFANA_URL/d/$GPU_UID/gpu-utilization"
else
    echo "⚠️  Failed to import GPU dashboard (may already exist)"
fi

# Clean up
rm -f /tmp/gpu-utilization-dashboard.json

echo ""
echo "========================================="
echo "✅ Dashboard Import Complete!"
echo "========================================="
echo ""
echo "📊 Available Dashboards:"
echo "- Ray Cluster Overview: $GRAFANA_URL/d/ray-cluster-overview"
echo "- GPU Utilization: $GRAFANA_URL/d/gpu-utilization"
echo ""
echo "🔍 To verify metrics are flowing:"
echo "1. Check Prometheus targets: $GRAFANA_URL/explore"
echo "2. Query: ray_node_cpu_utilization"
echo "3. If no data, check Ray metrics export"
echo ""