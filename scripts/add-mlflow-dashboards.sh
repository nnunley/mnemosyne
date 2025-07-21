#!/bin/bash
# Add MLflow training metrics dashboards to Grafana

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "Adding MLflow Training Dashboards"
echo "========================================="
echo ""

# Function to test URL accessibility
test_url() {
    local url=$1
    local timeout=3
    HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" --connect-timeout $timeout --max-time $timeout "$url" 2>/dev/null)
    [[ "$HTTP_CODE" =~ ^[23][0-9][0-9]$ ]]
}

# Get node IP and ports
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
GRAFANA_PORT=$(kubectl get svc grafana -n monitoring -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)
MLFLOW_PORT=$(kubectl get svc mlflow-external -n mlflow -o jsonpath='{.spec.ports[0].nodePort}' 2>/dev/null)

if [[ -z "$GRAFANA_PORT" || -z "$MLFLOW_PORT" ]]; then
    echo "❌ Could not find Grafana or MLflow services"
    exit 1
fi

GRAFANA_URL="http://$NODE_IP:$GRAFANA_PORT"
MLFLOW_URL="http://$NODE_IP:$MLFLOW_PORT"
GRAFANA_USER="admin"
GRAFANA_PASS="admin_secret"

# Test access
if ! test_url "$GRAFANA_URL"; then
    echo "❌ Grafana not accessible at $GRAFANA_URL"
    exit 1
fi

if ! test_url "$MLFLOW_URL"; then
    echo "❌ MLflow not accessible at $MLFLOW_URL"
    exit 1
fi

echo "✅ Grafana: $GRAFANA_URL"
echo "✅ MLflow: $MLFLOW_URL"
echo ""

# Get or create MLflow datasource
echo "🔄 Configuring MLflow datasource..."

# Check if MLflow datasource exists
MLFLOW_DS_CHECK=$(curl -s -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/datasources/name/MLflow" 2>/dev/null)

if [[ "$MLFLOW_DS_CHECK" == *"id"* ]]; then
    echo "✅ MLflow datasource already exists"
    MLFLOW_DS_UID=$(echo "$MLFLOW_DS_CHECK" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'mlflow'))")
else
    echo "🔄 Creating MLflow datasource..."
    
    # Create MLflow datasource (using JSON API plugin)
    MLFLOW_DS_JSON='{
      "name": "MLflow",
      "type": "grafana-json-datasource",
      "url": "'$MLFLOW_URL'",
      "access": "proxy",
      "isDefault": false,
      "jsonData": {
        "httpMethod": "GET",
        "timeInterval": "30s"
      }
    }'
    
    DS_RESPONSE=$(curl -s -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
        "$GRAFANA_URL/api/datasources" \
        -H "Content-Type: application/json" \
        -d "$MLFLOW_DS_JSON")
    
    MLFLOW_DS_UID=$(echo "$DS_RESPONSE" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'mlflow'))")
    echo "✅ MLflow datasource created with UID: $MLFLOW_DS_UID"
fi

# Get existing Prometheus datasource UID
PROM_DS_UID=$(curl -s -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/datasources/name/Prometheus" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'prometheus'))")

echo "✅ Prometheus datasource UID: $PROM_DS_UID"
echo ""

# Create comprehensive training dashboard
echo "📤 Creating Training Metrics Dashboard..."

cat > /tmp/training-dashboard.json << EOF
{
  "dashboard": {
    "id": null,
    "uid": "training-metrics",
    "title": "SmolLM3 Training Metrics",
    "tags": ["training", "mlflow", "sedd", "smollm3"],
    "timezone": "browser",
    "schemaVersion": 38,
    "version": 1,
    "refresh": "10s",
    "time": {
      "from": "now-1h",
      "to": "now"
    },
    "panels": [
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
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
            "unit": "short",
            "min": 0
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 12,
          "x": 0,
          "y": 0
        },
        "id": 1,
        "options": {
          "legend": {
            "calcs": ["lastNotNull", "mean", "min"],
            "displayMode": "table",
            "placement": "bottom"
          },
          "tooltip": {
            "mode": "multi",
            "sort": "desc"
          }
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_train_loss",
            "refId": "A",
            "legendFormat": "Training Loss"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_ce_loss",
            "refId": "B",
            "legendFormat": "Cross-Entropy Loss"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_entropy_loss",
            "refId": "C",
            "legendFormat": "Entropy Loss"
          }
        ],
        "title": "Training Loss",
        "type": "timeseries"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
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
                "type": "log",
                "log": 2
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
                  "value": 1000
                }
              ]
            },
            "unit": "short",
            "min": 1
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 12,
          "x": 12,
          "y": 0
        },
        "id": 2,
        "options": {
          "legend": {
            "calcs": ["lastNotNull", "mean", "min"],
            "displayMode": "table",
            "placement": "bottom"
          },
          "tooltip": {
            "mode": "multi",
            "sort": "desc"
          }
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_perplexity",
            "refId": "A",
            "legendFormat": "Perplexity"
          }
        ],
        "title": "Perplexity (Log Scale)",
        "type": "timeseries"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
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
                  "value": 0.001
                }
              ]
            },
            "unit": "scientific",
            "min": 0
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 12,
          "x": 0,
          "y": 8
        },
        "id": 3,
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
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_learning_rate",
            "refId": "A",
            "legendFormat": "Learning Rate"
          }
        ],
        "title": "Learning Rate",
        "type": "timeseries"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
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
                  "value": 20
                }
              ]
            },
            "unit": "decbytes",
            "min": 0
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 12,
          "x": 12,
          "y": 8
        },
        "id": 4,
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
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_gpu_memory_used",
            "refId": "A",
            "legendFormat": "GPU Memory Used"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_gpu_memory_reserved",
            "refId": "B",
            "legendFormat": "GPU Memory Reserved"
          }
        ],
        "title": "GPU Memory Usage",
        "type": "timeseries"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
        },
        "fieldConfig": {
          "defaults": {
            "color": {
              "mode": "thresholds"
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
            "unit": "short"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 4,
          "w": 6,
          "x": 0,
          "y": 16
        },
        "id": 5,
        "options": {
          "colorMode": "value",
          "graphMode": "area",
          "justifyMode": "auto",
          "orientation": "auto",
          "reduceOptions": {
            "values": false,
            "calcs": ["lastNotNull"],
            "fields": ""
          },
          "textMode": "auto"
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_train_loss",
            "refId": "A"
          }
        ],
        "title": "Current Loss",
        "type": "stat"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
        },
        "fieldConfig": {
          "defaults": {
            "color": {
              "mode": "thresholds"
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
                  "color": "yellow",
                  "value": 100
                },
                {
                  "color": "red",
                  "value": 1000
                }
              ]
            },
            "unit": "short"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 4,
          "w": 6,
          "x": 6,
          "y": 16
        },
        "id": 6,
        "options": {
          "colorMode": "value",
          "graphMode": "area",
          "justifyMode": "auto",
          "orientation": "auto",
          "reduceOptions": {
            "values": false,
            "calcs": ["lastNotNull"],
            "fields": ""
          },
          "textMode": "auto"
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_perplexity",
            "refId": "A"
          }
        ],
        "title": "Current Perplexity",
        "type": "stat"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
        },
        "fieldConfig": {
          "defaults": {
            "color": {
              "mode": "thresholds"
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
            "unit": "scientific"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 4,
          "w": 6,
          "x": 12,
          "y": 16
        },
        "id": 7,
        "options": {
          "colorMode": "value",
          "graphMode": "area",
          "justifyMode": "auto",
          "orientation": "auto",
          "reduceOptions": {
            "values": false,
            "calcs": ["lastNotNull"],
            "fields": ""
          },
          "textMode": "auto"
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "mlflow_learning_rate",
            "refId": "A"
          }
        ],
        "title": "Current Learning Rate",
        "type": "stat"
      },
      {
        "datasource": {
          "type": "prometheus",
          "uid": "$PROM_DS_UID"
        },
        "fieldConfig": {
          "defaults": {
            "color": {
              "mode": "thresholds"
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
            "unit": "short"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 4,
          "w": 6,
          "x": 18,
          "y": 16
        },
        "id": 8,
        "options": {
          "colorMode": "value",
          "graphMode": "area",
          "justifyMode": "auto",
          "orientation": "auto",
          "reduceOptions": {
            "values": false,
            "calcs": ["lastNotNull"],
            "fields": ""
          },
          "textMode": "auto"
        },
        "targets": [
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "ray_node_gpus_utilization * 100",
            "refId": "A"
          }
        ],
        "title": "GPU Utilization %",
        "type": "stat"
      }
    ]
  }
}
EOF

# Import the training dashboard
TRAINING_RESPONSE=$(curl -s -X POST -u $GRAFANA_USER:$GRAFANA_PASS \
    "$GRAFANA_URL/api/dashboards/db" \
    -H "Content-Type: application/json" \
    -d @/tmp/training-dashboard.json)

if [[ $TRAINING_RESPONSE == *"success"* ]] || [[ $TRAINING_RESPONSE == *"uid"* ]]; then
    TRAINING_UID=$(echo "$TRAINING_RESPONSE" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'training-metrics'))")
    echo "✅ Training Metrics dashboard imported!"
    echo "🎉 Available at: $GRAFANA_URL/d/$TRAINING_UID"
else
    echo "⚠️  Training dashboard import response: $TRAINING_RESPONSE"
fi

# Clean up
rm -f /tmp/training-dashboard.json

echo ""
echo "========================================="
echo "✅ MLflow Dashboard Setup Complete!"
echo "========================================="
echo ""
echo "📊 Available Dashboards:"
echo "- Training Metrics: $GRAFANA_URL/d/training-metrics"
echo "- Ray Cluster: $GRAFANA_URL/d/ray-cluster-overview"
echo "- GPU Metrics: $GRAFANA_URL/d/gpu-metrics"
echo ""
echo "📝 Note: MLflow metrics will appear once training starts producing data."
echo "The training job needs to log metrics to MLflow for them to show up in Grafana."
echo ""
echo "🔄 Check training status: ./scripts/monitor-training.sh"
echo ""