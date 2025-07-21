#!/usr/bin/env bash
# Deploy monitoring updates for SEDD training infrastructure

set -e

export KUBECONFIG=~/.kube/k3s-workstation-config

echo "🚀 Deploying Monitoring Updates for SEDD Training"
echo "================================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

log_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

log_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Check if kubectl is configured
if ! kubectl cluster-info &> /dev/null; then
    log_error "kubectl is not configured or cluster is not accessible"
    exit 1
fi

log_info "Cluster accessible - proceeding with deployment"

# 1. Update Prometheus configuration
log_info "Step 1: Updating Prometheus configuration"
if kubectl apply -f k3s-setup/monitoring/manifests/prometheus/prometheus-config.yaml; then
    log_success "Prometheus configuration updated"
else
    log_error "Failed to update Prometheus configuration"
    exit 1
fi

# 2. Restart Prometheus to pick up new configuration
log_info "Step 2: Restarting Prometheus deployment"
if kubectl rollout restart deployment/prometheus -n monitoring; then
    log_success "Prometheus deployment restarted"
    
    # Wait for rollout to complete
    log_info "Waiting for Prometheus rollout to complete..."
    kubectl rollout status deployment/prometheus -n monitoring --timeout=300s
    log_success "Prometheus rollout completed"
else
    log_warning "Prometheus deployment restart failed or not found"
fi

# 3. Update Ray cluster with Prometheus annotations
log_info "Step 3: Updating Ray cluster with Prometheus annotations"
if kubectl apply -k k8s/kustomize/base/raycluster; then
    log_success "Ray cluster configuration updated"
    
    # Wait for Ray cluster to be ready
    log_info "Waiting for Ray cluster to be ready..."
    kubectl wait --for=condition=Ready pod -l ray.io/cluster=sedd-ray-cluster -n ray-cluster --timeout=300s
    log_success "Ray cluster is ready"
else
    log_error "Failed to update Ray cluster configuration"
    exit 1
fi

# 4. Create dashboard provisioning ConfigMaps
log_info "Step 4: Creating dashboard provisioning ConfigMaps"

# Create dashboard provisioning config
if kubectl apply -f monitoring/dashboard-provisioning.yaml; then
    log_success "Dashboard provisioning configuration created"
else
    log_warning "Dashboard provisioning configuration failed"
fi

# Create ConfigMaps for each dashboard
log_info "Creating dashboard ConfigMaps..."

# Ray dashboard ConfigMap
kubectl create configmap grafana-dashboards-ray \
    --from-file=ray-dashboard.json=monitoring/ray-dashboard.json \
    --namespace=monitoring \
    --dry-run=client -o yaml | kubectl apply -f -

# SEDD training dashboard ConfigMap
kubectl create configmap grafana-dashboards-sedd \
    --from-file=sedd-training-dashboard.json=monitoring/sedd-training-dashboard.json \
    --namespace=monitoring \
    --dry-run=client -o yaml | kubectl apply -f -

# System metrics dashboard ConfigMap
kubectl create configmap grafana-dashboards-system \
    --from-file=system-metrics-dashboard.json=monitoring/system-metrics-dashboard.json \
    --namespace=monitoring \
    --dry-run=client -o yaml | kubectl apply -f -

log_success "Dashboard ConfigMaps created"

# 5. Update Grafana deployment to mount dashboard ConfigMaps
log_info "Step 5: Updating Grafana deployment"
if kubectl get deployment grafana -n monitoring &> /dev/null; then
    log_info "Grafana deployment found - updating with dashboard mounts"
    
    # Patch Grafana deployment to mount dashboard ConfigMaps
    kubectl patch deployment grafana -n monitoring --patch='
spec:
  template:
    spec:
      containers:
      - name: grafana
        volumeMounts:
        - name: dashboard-ray
          mountPath: /var/lib/grafana/dashboards/ray
        - name: dashboard-sedd
          mountPath: /var/lib/grafana/dashboards/sedd
        - name: dashboard-system
          mountPath: /var/lib/grafana/dashboards/system
        - name: dashboard-provisioning
          mountPath: /etc/grafana/provisioning/dashboards
      volumes:
      - name: dashboard-ray
        configMap:
          name: grafana-dashboards-ray
      - name: dashboard-sedd
        configMap:
          name: grafana-dashboards-sedd
      - name: dashboard-system
        configMap:
          name: grafana-dashboards-system
      - name: dashboard-provisioning
        configMap:
          name: grafana-dashboard-provisioning
'
    
    # Restart Grafana to pick up new dashboards
    kubectl rollout restart deployment/grafana -n monitoring
    log_success "Grafana deployment updated and restarted"
else
    log_warning "Grafana deployment not found - skipping dashboard mounting"
fi

# 6. Verify Prometheus is scraping Ray metrics
log_info "Step 6: Verifying Prometheus configuration"
sleep 30  # Wait for Prometheus to reload configuration

# Check if Prometheus is accessible
PROMETHEUS_URL="http://<gpu-host>:30090"
if curl -s "$PROMETHEUS_URL/api/v1/query?query=up" &> /dev/null; then
    log_success "Prometheus is accessible at $PROMETHEUS_URL"
    
    # Check if Ray metrics are being scraped
    if curl -s "$PROMETHEUS_URL/api/v1/query?query=up{job=\"ray-head\"}" | grep -q "\"result\""; then
        log_success "Ray head metrics are being scraped"
    else
        log_warning "Ray head metrics not found - check Prometheus targets"
    fi
    
    if curl -s "$PROMETHEUS_URL/api/v1/query?query=up{job=\"ray-workers\"}" | grep -q "\"result\""; then
        log_success "Ray worker metrics are being scraped"
    else
        log_warning "Ray worker metrics not found - check Prometheus targets"
    fi
else
    log_warning "Prometheus not accessible - check service configuration"
fi

# 7. Install Python dependencies for metrics collection
log_info "Step 7: Installing Python dependencies for metrics collection"
if command -v pip &> /dev/null; then
    pip install prometheus_client psutil
    log_success "Python dependencies installed"
else
    log_warning "pip not found - install prometheus_client and psutil manually"
fi

# 8. Display access information
echo ""
log_info "Deployment Summary"
echo "=================="
echo ""
echo "📊 Monitoring Services:"
echo "  • Prometheus: http://<gpu-host>:30090"
echo "  • Grafana: http://<gpu-host>:30301"
echo "  • Ray Dashboard: http://<gpu-host>:31011"
echo "  • MLflow: http://<gpu-host>:30500"
echo "  • Aim: http://<gpu-host>:30480"
echo ""
echo "🎯 Ray Cluster:"
echo "  • Client: ray://<gpu-host>:31010"
echo "  • Dashboard: http://<gpu-host>:31011"
echo "  • Metrics: http://<gpu-host>:31118"
echo ""
echo "📈 Dashboards Available:"
echo "  • Ray Cluster Monitoring (existing)"
echo "  • SEDD Training Progress (new)"
echo "  • System Metrics & Health (new)"
echo ""

# 9. Test metrics collection
log_info "Step 8: Testing metrics collection"
python3 -c "
import sys
import os
sys.path.append('monitoring')
try:
    from sedd_metrics import setup_sedd_metrics
    metrics = setup_sedd_metrics(metrics_port=8000)
    print('✅ SEDD metrics collection test successful')
    metrics.shutdown()
except Exception as e:
    print(f'⚠️  SEDD metrics collection test failed: {e}')
"

log_success "Monitoring deployment completed!"
echo ""
log_info "Next Steps:"
echo "1. Verify dashboards are loaded in Grafana"
echo "2. Check Prometheus targets are green" 
echo "3. Start training with metrics instrumentation"
echo "4. Monitor training progress in real-time"
echo ""
echo "🔍 Troubleshooting:"
echo "• Check Prometheus targets: curl $PROMETHEUS_URL/api/v1/targets"
echo "• Verify Ray metrics: curl http://<gpu-host>:31118/metrics"
echo "• Check Grafana logs: kubectl logs -n monitoring deployment/grafana"
echo ""