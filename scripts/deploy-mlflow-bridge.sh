#!/bin/bash
# Deploy MLflow-Prometheus bridge for training metrics

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "🌉 Deploying MLflow-Prometheus Bridge"
echo "========================================="
echo ""

# Deploy the bridge
echo "🚀 Deploying MLflow-Prometheus bridge..."
kubectl apply -f k8s/mlflow-prometheus-bridge.yaml

# Wait for deployment to be ready
echo "⏳ Waiting for bridge to be ready..."
kubectl wait --for=condition=ready pod -l app=mlflow-prometheus-bridge -n monitoring --timeout=60s

# Check deployment status
echo ""
echo "📊 Bridge deployment status:"
kubectl get pods -n monitoring -l app=mlflow-prometheus-bridge
kubectl get svc -n monitoring -l app=mlflow-prometheus-bridge

# Test bridge metrics endpoint
echo ""
echo "🧪 Testing bridge metrics endpoint..."
sleep 5

POD_NAME=$(kubectl get pods -n monitoring -l app=mlflow-prometheus-bridge -o jsonpath='{.items[0].metadata.name}')
if [[ -n "$POD_NAME" ]]; then
    echo "📈 Bridge metrics preview:"
    kubectl exec -n monitoring $POD_NAME -- curl -s http://localhost:8000/metrics | head -20
    echo ""
    echo "✅ Bridge is exposing metrics at: http://mlflow-prometheus-bridge.monitoring.svc.cluster.local:8000/metrics"
else
    echo "❌ Bridge pod not found"
fi

# Update Prometheus configuration to scrape bridge
echo ""
echo "🔧 Updating Prometheus configuration..."

# Create ServiceMonitor for bridge
cat > /tmp/mlflow-bridge-servicemonitor.yaml << 'EOF'
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: mlflow-prometheus-bridge
  namespace: monitoring
  labels:
    app: mlflow-prometheus-bridge
spec:
  selector:
    matchLabels:
      app: mlflow-prometheus-bridge
  endpoints:
  - port: metrics
    interval: 15s
    path: /metrics
EOF

# Apply ServiceMonitor
kubectl apply -f /tmp/mlflow-bridge-servicemonitor.yaml

# Check if Prometheus operator is available, otherwise update ConfigMap
if kubectl get crd servicemonitors.monitoring.coreos.com >/dev/null 2>&1; then
    echo "✅ ServiceMonitor created for Prometheus Operator"
else
    echo "🔧 Updating Prometheus ConfigMap for scraping..."
    
    # Get current Prometheus config
    kubectl get configmap prometheus-config -n monitoring -o yaml > /tmp/prometheus-config-backup.yaml
    
    # Add bridge scrape job
    cat > /tmp/prometheus-bridge-job.yaml << 'EOF'
  - job_name: 'mlflow-bridge'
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
    - source_labels: [__address__]
      target_label: __address__
      regex: (.+)
      replacement: ${1}
    scrape_interval: 15s
    metrics_path: /metrics
EOF

    # Check if prometheus config exists
    if kubectl get configmap prometheus-config -n monitoring >/dev/null 2>&1; then
        # Add the job to existing config
        kubectl patch configmap prometheus-config -n monitoring --type merge -p '{"data":{"prometheus.yml":"global:\n  scrape_interval: 15s\n  evaluation_interval: 15s\n\nscrape_configs:\n  - job_name: \"prometheus\"\n    static_configs:\n    - targets: [\"localhost:9090\"]\n\n  - job_name: \"mlflow-bridge\"\n    kubernetes_sd_configs:\n    - role: endpoints\n      namespaces:\n        names:\n        - monitoring\n    relabel_configs:\n    - source_labels: [__meta_kubernetes_service_name]\n      action: keep\n      regex: mlflow-prometheus-bridge\n    - source_labels: [__meta_kubernetes_endpoint_port_name]\n      action: keep\n      regex: metrics\n    scrape_interval: 15s\n    metrics_path: /metrics\n"}}'
        
        # Restart Prometheus to pick up config
        kubectl rollout restart deployment prometheus -n monitoring
        echo "✅ Prometheus configuration updated and restarted"
    else
        echo "⚠️  Prometheus ConfigMap not found, manual configuration needed"
    fi
fi

# Clean up temp files
rm -f /tmp/mlflow-bridge-servicemonitor.yaml /tmp/prometheus-bridge-job.yaml

echo ""
echo "🔄 Waiting for bridge to start collecting metrics..."
sleep 10

# Check bridge logs
echo ""
echo "📋 Bridge logs:"
kubectl logs -n monitoring -l app=mlflow-prometheus-bridge --tail=20

echo ""
echo "========================================="
echo "✅ MLflow-Prometheus Bridge Deployed!"
echo "========================================="
echo ""
echo "📊 Bridge Service:"
echo "   Internal: http://mlflow-prometheus-bridge.monitoring.svc.cluster.local:8000"
echo "   Metrics: http://mlflow-prometheus-bridge.monitoring.svc.cluster.local:8000/metrics"
echo ""
echo "📈 Expected MLflow metrics in Prometheus:"
echo "   - mlflow_train_loss"
echo "   - mlflow_ce_loss"
echo "   - mlflow_entropy_loss"
echo "   - mlflow_perplexity"
echo "   - mlflow_learning_rate"
echo "   - mlflow_gpu_memory_used"
echo "   - mlflow_training_active"
echo ""
echo "🎯 Next steps:"
echo "1. Check Prometheus targets: http://NODE_IP:PROM_PORT/targets"
echo "2. Query MLflow metrics: http://NODE_IP:PROM_PORT/graph"
echo "3. View in Grafana: http://NODE_IP:30301"
echo "4. Import training dashboard: ./scripts/add-mlflow-dashboards.sh"
echo ""
echo "🔄 Monitor: ./scripts/monitor-training.sh"