#!/bin/bash
# Stabilize the monitoring stack with consistent configuration

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "========================================="
echo "Monitoring Stack Stabilization"
echo "========================================="
echo ""

# First, let's check what's currently running
echo "📊 Current Monitoring Stack Status:"
echo ""
echo "Grafana:"
kubectl get deploy grafana -n monitoring -o wide
kubectl get svc grafana -n monitoring
echo ""
echo "Prometheus:"
kubectl get deploy prometheus -n monitoring -o wide
kubectl get svc prometheus -n monitoring
echo ""

# Clean up old replicasets
echo "🧹 Cleaning up old replicasets..."
kubectl delete rs -n monitoring -l app.kubernetes.io/name=grafana --field-selector metadata.name!=grafana-85d878bfd8
kubectl delete rs -n monitoring -l app.kubernetes.io/name=prometheus --field-selector metadata.name!=prometheus-57589f776f

# Update Grafana service to stable NodePort
echo ""
echo "🔧 Updating Grafana service to stable NodePort 30301..."
kubectl patch svc grafana -n monitoring --type='json' -p='[{"op": "replace", "path": "/spec/ports/0/nodePort", "value": 30301}]'

# Verify the update
sleep 2
echo ""
echo "✅ Updated Grafana service:"
kubectl get svc grafana -n monitoring

# Ensure Prometheus is properly configured
echo ""
echo "🔧 Verifying Prometheus configuration..."
cat > /tmp/prometheus-config-patch.yaml << 'EOF'
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-config
  namespace: monitoring
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
      evaluation_interval: 15s
    
    scrape_configs:
    # Kubernetes nodes
    - job_name: 'kubernetes-nodes'
      kubernetes_sd_configs:
      - role: node
      relabel_configs:
      - source_labels: [__address__]
        regex: '(.*):10250'
        replacement: '${1}:9100'
        target_label: __address__
    
    # Ray cluster metrics
    - job_name: 'ray-cluster'
      kubernetes_sd_configs:
      - role: pod
        namespaces:
          names:
          - ray-cluster
      relabel_configs:
      - source_labels: [__meta_kubernetes_pod_label_ray_io_node_type]
        action: keep
        regex: head
      - source_labels: [__address__]
        action: replace
        regex: ([^:]+)(?::\d+)?
        replacement: $1:8080
        target_label: __address__
      - source_labels: [__meta_kubernetes_pod_name]
        target_label: pod
      - source_labels: [__meta_kubernetes_namespace]
        target_label: namespace
      metric_relabel_configs:
      - source_labels: [__name__]
        regex: 'ray_.*'
        action: keep
    
    # Ray worker metrics
    - job_name: 'ray-workers'
      kubernetes_sd_configs:
      - role: pod
        namespaces:
          names:
          - ray-cluster
      relabel_configs:
      - source_labels: [__meta_kubernetes_pod_label_ray_io_node_type]
        action: keep
        regex: worker
      - source_labels: [__address__]
        action: replace
        regex: ([^:]+)(?::\d+)?
        replacement: $1:8080
        target_label: __address__
      - source_labels: [__meta_kubernetes_pod_name]
        target_label: pod
      - source_labels: [__meta_kubernetes_namespace]
        target_label: namespace
      metric_relabel_configs:
      - source_labels: [__name__]
        regex: 'ray_.*'
        action: keep
EOF

# Check if prometheus config exists
if kubectl get configmap prometheus-config -n monitoring &>/dev/null; then
    echo "Prometheus config exists, updating..."
    kubectl apply -f /tmp/prometheus-config-patch.yaml
else
    echo "Creating Prometheus config..."
    kubectl create -f /tmp/prometheus-config-patch.yaml
fi

# Restart Prometheus to pick up config changes
echo ""
echo "🔄 Restarting Prometheus..."
kubectl rollout restart deployment prometheus -n monitoring

# Wait for services to be ready
echo ""
echo "⏳ Waiting for services to stabilize..."
kubectl wait --for=condition=available --timeout=60s deployment/grafana -n monitoring
kubectl wait --for=condition=available --timeout=60s deployment/prometheus -n monitoring

# Test accessibility
echo ""
echo "🔍 Testing service accessibility..."
GRAFANA_URL="http://<gpu-host>:30301"
PROM_URL="http://<gpu-host>:30090"

echo -n "Grafana: "
curl -s -o /dev/null -w "%{http_code}" $GRAFANA_URL/api/health && echo " ✅" || echo " ❌"

echo -n "Prometheus: "
curl -s -o /dev/null -w "%{http_code}" $PROM_URL/-/healthy && echo " ✅" || echo " ❌"

# Reset Grafana password
echo ""
echo "🔐 Resetting Grafana admin password..."
GRAFANA_POD=$(kubectl get pods -n monitoring -l app.kubernetes.io/name=grafana -o jsonpath='{.items[0].metadata.name}')
kubectl exec -n monitoring $GRAFANA_POD -- grafana-cli admin reset-admin-password admin

# Configure Prometheus datasource in Grafana
echo ""
echo "🔗 Configuring Prometheus datasource in Grafana..."
sleep 5  # Give Grafana time to fully start

cat > /tmp/prometheus-ds.json << EOF
{
  "name": "Prometheus",
  "type": "prometheus",
  "access": "proxy",
  "url": "http://prometheus.monitoring.svc.cluster.local:9090",
  "isDefault": true,
  "jsonData": {
    "httpMethod": "POST",
    "timeInterval": "15s"
  }
}
EOF

# Delete existing Prometheus datasource if it exists
curl -X DELETE -u admin:admin $GRAFANA_URL/api/datasources/name/Prometheus 2>/dev/null

# Create new datasource
curl -X POST -u admin:admin \
    $GRAFANA_URL/api/datasources \
    -H "Content-Type: application/json" \
    -d @/tmp/prometheus-ds.json

# Clean up temp files
rm -f /tmp/prometheus-config-patch.yaml /tmp/prometheus-ds.json

echo ""
echo "========================================="
echo "✅ Monitoring Stack Stabilized!"
echo "========================================="
echo ""
echo "📊 Access URLs (stable):"
echo "- Grafana: $GRAFANA_URL (admin/admin)"
echo "- Prometheus: $PROM_URL"
echo ""
echo "📈 Next Steps:"
echo "1. Access Grafana at $GRAFANA_URL"
echo "2. Run: ./scripts/import-grafana-dashboards.sh"
echo "3. Check Ray metrics at: $PROM_URL/targets"
echo ""
echo "🔍 Verify Ray metrics are being scraped:"
echo "kubectl exec -n ray-cluster \$(kubectl get pods -n ray-cluster -l ray.io/node-type=head -o jsonpath='{.items[0].metadata.name}') -- curl -s localhost:8080/metrics | head -20"
echo ""