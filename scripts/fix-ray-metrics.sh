#!/bin/bash
# Fix Ray cluster metrics in Prometheus and Grafana

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "🔧 Fixing Ray Cluster Metrics"
echo "========================================="
echo ""

# Get node IP
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')

# Check Ray cluster endpoints
echo "🔍 Ray cluster endpoints:"
kubectl get svc -n ray-cluster -o wide | grep -E "(ray|metrics)"
echo ""

# Check if Ray services are exposing metrics
echo "🧪 Testing Ray metrics endpoints..."

# Test Ray head metrics
RAY_HEAD_IP=$(kubectl get pod sedd-ray-efficient-head -n ray-cluster -o jsonpath='{.status.podIP}')
echo "Ray head IP: $RAY_HEAD_IP"

# Test each Ray worker metrics
RAY_WORKERS=$(kubectl get pods -n ray-cluster -l ray.io/node-type=worker -o jsonpath='{.items[*].metadata.name}')
echo "Ray workers: $RAY_WORKERS"
echo ""

# Create Ray metrics ServiceMonitor
echo "📊 Creating Ray metrics ServiceMonitor..."
cat > /tmp/ray-metrics-servicemonitor.yaml << 'EOF'
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: ray-cluster-metrics
  namespace: monitoring
  labels:
    app: ray-cluster
spec:
  selector:
    matchLabels:
      ray.io/cluster: sedd-ray-efficient
  endpoints:
  - port: metrics
    interval: 15s
    path: /metrics
  - port: 8080
    interval: 15s
    path: /metrics
  namespaceSelector:
    matchNames:
    - ray-cluster
EOF

# Apply if Prometheus operator is available
if kubectl get crd servicemonitors.monitoring.coreos.com >/dev/null 2>&1; then
    kubectl apply -f /tmp/ray-metrics-servicemonitor.yaml
    echo "✅ Ray ServiceMonitor created"
else
    echo "⚠️  Prometheus operator not available, updating ConfigMap..."
    
    # Update Prometheus config to include Ray metrics
    cat > /tmp/prometheus-ray-config.yaml << 'EOF'
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: "prometheus"
    static_configs:
    - targets: ["localhost:9090"]

  - job_name: "mlflow-bridge"
    kubernetes_sd_configs:
    - role: endpoints
      namespaces:
        names:
        - monitoring
    relabel_configs:
    - source_labels: [__meta_kubernetes_service_name]
      action: keep
      regex: mlflow-prometheus-bridge
    - source_labels: [__meta_kubernetes_endpoint_port_name]
      action: keep
      regex: metrics
    scrape_interval: 15s
    metrics_path: /metrics

  - job_name: "ray-cluster"
    kubernetes_sd_configs:
    - role: pod
      namespaces:
        names:
        - ray-cluster
    relabel_configs:
    - source_labels: [__meta_kubernetes_pod_label_ray_io_cluster]
      action: keep
      regex: sedd-ray-efficient
    - source_labels: [__meta_kubernetes_pod_container_port_name]
      action: keep
      regex: metrics
    - source_labels: [__meta_kubernetes_pod_ip]
      target_label: __address__
      replacement: ${1}:8080
    - source_labels: [__meta_kubernetes_pod_name]
      target_label: instance
    - source_labels: [__meta_kubernetes_pod_label_ray_io_node_type]
      target_label: ray_node_type
    scrape_interval: 15s
    metrics_path: /metrics
EOF

    # Update Prometheus ConfigMap
    kubectl create configmap prometheus-config --from-file=prometheus.yml=/tmp/prometheus-ray-config.yaml -n monitoring --dry-run=client -o yaml | kubectl apply -f -
    
    # Restart Prometheus
    kubectl rollout restart deployment prometheus -n monitoring
    echo "✅ Prometheus configuration updated"
fi

echo ""
echo "🔄 Waiting for Prometheus to restart..."
sleep 15

# Check if metrics are being collected
echo "🧪 Testing Ray metrics collection..."
RAY_METRICS_COUNT=$(curl -s "http://$NODE_IP:30090/api/v1/label/__name__/values" | grep -o "ray_" | wc -l)
echo "Ray metrics found: $RAY_METRICS_COUNT"

if [ "$RAY_METRICS_COUNT" -gt 0 ]; then
    echo "✅ Ray metrics are being collected"
else
    echo "⚠️  Ray metrics not found, checking endpoints..."
    
    # Show available metrics endpoints
    echo "Available Prometheus targets:"
    curl -s "http://$NODE_IP:30090/api/v1/targets" | python3 -c "
import json, sys
data = json.load(sys.stdin)
for target in data['data']['activeTargets']:
    job = target['labels'].get('job', 'unknown')
    health = target['health']
    endpoint = target['scrapeUrl']
    print(f'- {job}: {health} ({endpoint})')
"
fi

echo ""
echo "📊 Recreating Ray Cluster Dashboard..."

# Get Prometheus datasource UID
PROM_DS_UID=$(curl -s -u admin:admin_secret "http://$NODE_IP:30301/api/datasources/name/Prometheus" | python3 -c "import sys, json; data = json.load(sys.stdin); print(data.get('uid', 'prometheus'))")

# Create updated Ray dashboard
cat > /tmp/ray-dashboard.json << EOF
{
  "dashboard": {
    "id": null,
    "uid": "ray-cluster-overview",
    "title": "Ray Cluster Overview",
    "tags": ["ray", "cluster", "distributed"],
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
          "y": 0
        },
        "id": 1,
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
            "expr": "count(ray_node_cpu_count)",
            "refId": "A"
          }
        ],
        "title": "Ray Nodes",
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
          "x": 6,
          "y": 0
        },
        "id": 2,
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
            "expr": "sum(ray_node_gpus)",
            "refId": "A"
          }
        ],
        "title": "Total GPUs",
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
            "unit": "percent"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 12,
          "x": 0,
          "y": 4
        },
        "id": 3,
        "options": {
          "legend": {
            "calcs": ["lastNotNull"],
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
            "expr": "ray_node_cpu_utilization * 100",
            "refId": "A",
            "legendFormat": "CPU {{instance}}"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "ray_node_mem_used / ray_node_mem_total * 100",
            "refId": "B",
            "legendFormat": "Memory {{instance}}"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "ray_node_gpus_utilization * 100",
            "refId": "C",
            "legendFormat": "GPU {{instance}}"
          }
        ],
        "title": "Resource Utilization",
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
                  "value": 80
                }
              ]
            },
            "unit": "short"
          },
          "overrides": []
        },
        "gridPos": {
          "h": 8,
          "w": 12,
          "x": 12,
          "y": 4
        },
        "id": 4,
        "options": {
          "legend": {
            "calcs": ["lastNotNull"],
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
            "expr": "ray_tasks_running",
            "refId": "A",
            "legendFormat": "Running Tasks"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "ray_tasks_finished",
            "refId": "B",
            "legendFormat": "Finished Tasks"
          },
          {
            "datasource": {
              "type": "prometheus",
              "uid": "$PROM_DS_UID"
            },
            "expr": "ray_actors_alive",
            "refId": "C",
            "legendFormat": "Alive Actors"
          }
        ],
        "title": "Tasks and Actors",
        "type": "timeseries"
      }
    ]
  }
}
EOF

# Import the dashboard
DASHBOARD_RESPONSE=$(curl -s -X POST -u admin:admin_secret \
    "http://$NODE_IP:30301/api/dashboards/db" \
    -H "Content-Type: application/json" \
    -d @/tmp/ray-dashboard.json)

if [[ $DASHBOARD_RESPONSE == *"success"* ]] || [[ $DASHBOARD_RESPONSE == *"uid"* ]]; then
    echo "✅ Ray Cluster Dashboard updated!"
    echo "🎉 Available at: http://$NODE_IP:30301/d/ray-cluster-overview"
else
    echo "⚠️  Dashboard update response: $DASHBOARD_RESPONSE"
fi

# Clean up
rm -f /tmp/ray-metrics-servicemonitor.yaml /tmp/prometheus-ray-config.yaml /tmp/ray-dashboard.json

echo ""
echo "========================================="
echo "✅ Ray Metrics Fix Complete!"
echo "========================================="
echo ""
echo "🔗 Access points:"
echo "- Ray Dashboard: http://$NODE_IP:30301/d/ray-cluster-overview"
echo "- Training Metrics: http://$NODE_IP:30301/d/training-metrics"
echo "- Prometheus: http://$NODE_IP:30090"
echo ""
echo "🔍 Verify metrics with:"
echo "curl -s 'http://$NODE_IP:30090/api/v1/label/__name__/values' | grep ray"